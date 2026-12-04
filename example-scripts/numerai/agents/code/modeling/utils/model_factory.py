from __future__ import annotations

def build_model(
    model_type: str,
    model_params: dict,
    model_config: dict | None = None,
    *,
    feature_cols: list[str] | None = None,
):
    model_config = model_config or {}
    if model_type == "LGBMRegressor":
        from agents.code.modeling.models.lgbm_regressor import LGBMRegressor
        model = LGBMRegressor(feature_cols=feature_cols, **model_params)
    elif model_type == "RidgeControl":
        from agents.code.modeling.models.ridge_control import RidgeControl
        model = RidgeControl(feature_cols=feature_cols, **model_params)
    elif model_type == "TorchTabularRegressor":
        try:
            from agents.code.modeling.models.torch_tabular_regressor import TorchTabularRegressor
        except ImportError as exc:
            raise ImportError("TorchTabularRegressor requires the optional CPU PyTorch package.") from exc
        model = TorchTabularRegressor(feature_cols=feature_cols, **model_params)
    elif model_type == "TabMRegressor":
        try:
            from agents.code.modeling.models.tabm_regressor import TabMRegressor
        except ImportError as exc:
            raise ImportError("TabMRegressor requires the optional CPU PyTorch package.") from exc
        model = TabMRegressor(feature_cols=feature_cols, **model_params)
    else:
        raise ValueError(
            "Unsupported model type: "
            f"{model_type}. Supported types: LGBMRegressor, RidgeControl, TorchTabularRegressor, TabMRegressor"
        )

    target_transform = model_config.get("target_transform")
    if target_transform:
        from agents.code.modeling.utils.target_transforms import TargetTransformWrapper

        model = TargetTransformWrapper(model, target_transform)
    return model
