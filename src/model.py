import xgboost as xgb


def get_model():
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=20,
        reg_lambda=1,
        reg_alpha=0.1
    )
    return model