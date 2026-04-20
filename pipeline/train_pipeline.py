from src.preprocessing import load_data, preprocess_data
from src.oversampling import apply_oversampling
from src.lstm_model import prepare_lstm_data, build_lstm
from src.hybrid_model import extract_features, train_rf

from sklearn.metrics import classification_report
import numpy as np

def run_pipeline():
    train_df, test_df = load_data(
        "data/raw/mitbih_train.csv",
        "data/raw/mitbih_test.csv"
    )

    X_train, X_test, y_train, y_test = preprocess_data(train_df, test_df)

    X_res, y_res = apply_oversampling(X_train, y_train)

    X_lstm, y_lstm = prepare_lstm_data(X_res, y_res)
    X_test_lstm, _ = prepare_lstm_data(X_test, y_test)

    lstm = build_lstm((X_lstm.shape[1], 1))
    lstm.fit(X_lstm, y_lstm, epochs=5, batch_size=64)

    X_feat_train = extract_features(lstm, X_lstm)
    X_feat_test  = extract_features(lstm, X_test_lstm)

    rf = train_rf(X_feat_train, y_res)

    y_pred = rf.predict(X_feat_test)

    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    run_pipeline()
