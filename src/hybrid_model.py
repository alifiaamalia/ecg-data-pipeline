from tensorflow.keras.models import Model
from sklearn.ensemble import RandomForestClassifier

def extract_features(lstm_model, X):
    feature_extractor = Model(
        inputs=lstm_model.input,
        outputs=lstm_model.layers[-2].output
    )
    return feature_extractor.predict(X)

def train_rf(X_feat, y):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_feat, y)
    return rf
