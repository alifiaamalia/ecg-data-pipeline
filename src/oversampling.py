from imblearn.over_sampling import RandomOverSampler

def apply_oversampling(X, y):
    ros = RandomOverSampler(random_state=42)
    X_res, y_res = ros.fit_resample(X, y)
    return X_res, y_res
