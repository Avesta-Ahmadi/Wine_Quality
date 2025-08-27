import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve
from src.config import random_state, table_dir, fig_dir, model_dir

def modeling(x_train, x_test, y_train, y_test, winetype):
    # Model training using cross validation
    scoring = ['accuracy', 'precision', 'recall', 'f1']
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Logistic regression 
    lr = LogisticRegression(penalty='l2', C=1, class_weight='balanced', random_state=random_state, max_iter=100)
    lr_results = cross_validate(lr, x_train, y_train, scoring=scoring, cv=cv_strategy)
    with open(table_dir+'/results.txt', 'w') as file:
        file.write(f'Logistic Regression on {winetype} wine data:\n')
        file.write(f'training accuracy of Logistic Regression with C=1: {lr_results['test_accuracy'].mean():>6.3f}\n')
        file.write(f'training precision of Logistic Regression with C=1: {lr_results['test_precision'].mean():>6.3f}\n')
        file.write(f'trainin recall of Logistic Regression with C=1: {lr_results['test_recall'].mean():>6.3f}\n')
        file.write(f'training F1 score of Logistic Regression with C=1: {lr_results['test_f1'].mean():>6.3f}\n\n\n')

    ### investigating the effect of regularization on training accuracy:
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Investigating the effect of regularization parameter on the accuracy:\n')
    Cs = [0.1, 0.5, 1] 
    for i in Cs:
        lr = LogisticRegression(penalty='l2', C=i, class_weight='balanced', random_state=random_state, max_iter=100)
        lr_results = cross_validate(lr, x_train, y_train, scoring=scoring, cv=cv_strategy)
        with open(table_dir+'/results.txt', 'a') as file:
            file.write(f'training accuracy of Logistic Regression with regularization parameter of C={i:.1f}: {lr_results['test_accuracy'].mean():>6.3f}\n')
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('\n\n')

    ### re-train the logistic regression model on the entire training set. test on test set.
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Training the logistic regression model on the whole training set of data with C=0.5:\n')
    lr = LogisticRegression(penalty='l2', C=0.5, class_weight='balanced', random_state=random_state, max_iter=100)
    lr.fit(x_train, y_train)
    joblib.dump(lr, model_dir+f'/logistic_{winetype}Wine.joblib')
    preds = lr.predict(x_test)
    with open(table_dir+'/results.txt', 'a') as file:
        file.write(f'testing accuracy of Logistic Regression: {accuracy_score(y_test, preds):>6.3f}\n')
        file.write(f'testing precision of Logistic Regression: {precision_score(y_test, preds):>6.3f}\n')
        file.write(f'testing recall of Logistic Regression: {recall_score(y_test, preds):>6.3f}\n')
        file.write(f'testing F1 score of Logistic Regression: {f1_score(y_test, preds):>6.3f}\n\n\n')



    # Random Forest classification
    rf = RandomForestClassifier(n_estimators=500, criterion='gini', max_depth=8, max_features=7, class_weight='balanced', random_state=random_state)
    rf_results = cross_validate(rf, x_train, y_train, scoring=scoring, cv=cv_strategy)
    with open(table_dir+'/results.txt', 'a') as file:
        file.write(f'Random Forest Classification on {winetype} wine data:\n')
        file.write(f'training accuracy of RandomForest with 500 trees and max depth of 8 and max_features of 7: {rf_results['test_accuracy'].mean():>6.3f}\n')
        file.write(f'training precision of RandomForest with 500 trees and max depth of 8 and max_features of 7: {rf_results['test_precision'].mean():>6.3f}\n')
        file.write(f'training recall of RandomForest with 500 trees and max depth of 8 and max_features of 7: {rf_results['test_recall'].mean():>6.3f}\n')
        file.write(f'training F1 score of RandomForest with 500 trees and max depth of 8 and max_features of 7: {rf_results['test_f1'].mean():>6.3f}\n\n\n')

    ### investigating effect of parameters on performance:
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Investigatign the effect of hyperparameters on testing accuracy:\n')
    trees = [100, 500, 1000]
    depths = [5, 7, 9]
    for i in trees:
        for j in depths:
            rf = RandomForestClassifier(n_estimators=i, max_depth=j, max_features=7, class_weight='balanced', random_state=random_state)
            rf_results = cross_validate(rf, x_train, y_train, scoring=scoring, cv=cv_strategy)
            with open(table_dir+'/results.txt', 'a') as file:
                file.write(f'training accuracy of RandomForest with {i} trees and max depth of {j}: {rf_results['test_accuracy'].mean():>6.3f}\n')
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('\n\n\n')

    ### Training a RF model on whole training set of data with optimal hyperparameters:
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Training a RF model on the whole training set of data with optimal hyperparameters:\n')
    rf = RandomForestClassifier(n_estimators=500, criterion='gini', max_depth=9, max_features=7, class_weight='balanced', random_state=random_state)
    rf.fit(x_train, y_train)
    joblib.dump(rf, model_dir+f'/RandomForest_{winetype}Wine.joblib')
    preds = rf.predict(x_test)
    with open(table_dir+'/results.txt', 'a') as file:
        file.write(f'testing accuracy of RandomForest with 500 trees and max_depth of 9 and max features of 7: {accuracy_score(y_test, preds):>6.3f}\n')
        file.write(f'testing precision of RandomForest with 500 trees and max_depth of 9 and max features of 7: {precision_score(y_test, preds):>6.3f}\n')
        file.write(f'testing recall of RandomForest with 500 trees and max_depth of 9 and max features of 7: {recall_score(y_test, preds):>6.3f}\n')
        file.write(f'testing F1 score of RandomForest with 500 trees and max_depth of 9 and max features of 7: {f1_score(y_test, preds):>6.3f}\n\n\n')






    # Support vector classifier implementation
    svc = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=random_state)
    svc_results = cross_validate(svc, x_train, y_train, scoring=scoring, cv=cv_strategy)
    with open(table_dir+'/results.txt', 'a') as file:
        file.write(f'Support Vector Classifier on {winetype} wine data:\n')
        file.write(f'training accuracy of SVC with C=1.0 and RBF kernel: {svc_results['test_accuracy'].mean():>6.3f}\n')
        file.write(f'training precision of SVC with C=1.0 and RBF kernel: {svc_results['test_precision'].mean():>6.3f}\n')
        file.write(f'training recall of SVC with C=1.0 and RBF kernel: {svc_results['test_recall'].mean():>6.3f}\n')
        file.write(f'training F1 score of SVC with C=1.0 and RBF kernel: {svc_results['test_f1'].mean():>6.3f}\n\n\n')


    ### Investigating the effect of regularization parameter on the performance:
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Investigating the effect of regularization parameter on the performance:\n')
    Cs = [0.1, 1.0, 10]
    for c in Cs:
        svc = SVC(kernel='rbf', C=c, gamma='scale', random_state=random_state)
        svc_results = cross_validate(svc, x_train, y_train, scoring=scoring, cv=cv_strategy)
        with open(table_dir+'/results.txt', 'a') as file:
            file.write(f'training accuracy of SVC with C={c} and RBF kernel: {svc_results['test_accuracy'].mean():>6.3f}\n')
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('\n\n\n')

    ### retrain on all training data with optimal parameters
    svc = SVC(kernel='rbf', C=10, gamma='scale', random_state=random_state)
    svc.fit(x_train, y_train)
    joblib.dump(svc, model_dir+f'/SVC_{winetype}Wine.joblib')
    preds = svc.predict(x_test)
    with open(table_dir+'/results.txt', 'a') as file:
        file.write('Retrain the SVC model on the whole training set with optimal parameters:\n')
        file.write(f'testing accuracy of SVC with C=10 and RBF kernel: {accuracy_score(y_test, preds):>6.3f}\n')
        file.write(f'testing precision of SVC with C=10 and RBF kernel: {precision_score(y_test, preds):>6.3f}\n')
        file.write(f'testing recall of SVC with C=10 and RBF kernel: {recall_score(y_test, preds):>6.3f}\n')
        file.write(f'testing F1 score of SVC with C=10 and RBF kernel: {f1_score(y_test, preds):>6.3f}\n')



    # genrating ROC curve for best models 
    lr = LogisticRegression(penalty='l2', C=0.5, class_weight='balanced', random_state=random_state, max_iter=100)
    lr.fit(x_train, y_train)
    probs_lr = lr.predict_proba(x_test)[:,1]
    rf = RandomForestClassifier(n_estimators=500, criterion='gini', max_depth=9, max_features=7, class_weight='balanced', random_state=random_state)
    rf.fit(x_train, y_train)
    probs_rf = rf.predict_proba(x_test)[:,1]
    svc = SVC(kernel='rbf', C=10, gamma='scale', random_state=random_state, probability=True)
    svc.fit(x_train, y_train)
    probs_svc = svc.predict_proba(x_test)[:,1]
    fpr_lr, tpr_lr, thresholds_lr = roc_curve(y_test, probs_lr)
    fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, probs_rf)
    fpr_svc, tpr_svc, thresholds_svc = roc_curve(y_test, probs_svc)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, color='blue', lw=2, label='Logistic Regression')
    plt.plot(fpr_rf, tpr_rf, color='red', lw=2, label='Random Forest')
    plt.plot(fpr_svc, tpr_svc, color='green', lw=2, label='Support Vector Classifier')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title(f'Receiver Operating Characteristic (ROC) Curve on {winetype} wine data')
    plt.legend(loc='lower right')
    plt.show()
    plt.savefig(fig_dir+'/ROC')
