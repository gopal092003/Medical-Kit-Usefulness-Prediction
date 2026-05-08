from sklearn.model_selection import StratifiedKFold, cross_val_score


def run_cv(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc"
    )
    
    return scores


def train_model(model, X, y):
    model.fit(X, y)
    return model