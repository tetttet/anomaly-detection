from sklearn.metrics import f1_score

def compute_f1(y_true, y_pred):
    """
    F1-score macro
    """
    return f1_score(y_true, y_pred, average='macro')
