import importlib

try:
    st = importlib.import_module('streamlit')
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("Streamlit is required. Install it with: pip install streamlit") from exc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

st.set_page_config(page_title='Wine Classification: RF & PCA', layout='wide')
st.title('🍷 Wine Classification: Random Forest Before vs After PCA')
st.caption('Both models use the same train/test split and Random Forest settings. PCA is fitted only on training data.')

@st.cache_data
def get_data():
    wine = load_wine(as_frame=True)
    return wine.data, wine.target, list(wine.target_names)

X, y, names = get_data()

with st.sidebar:
    st.header('Experiment settings')
    test_size = st.slider('Test set (%)', 15, 40, 20, 5)
    n_estimators = st.slider('Number of trees', 50, 300, 100, 25)
    n_components = st.slider('PCA components', 2, X.shape[1], 5)
    seed = st.number_input('Random state', min_value=0, max_value=100000, value=42)
    if st.button('Reset trained models'):
        st.session_state.pop('trained', None)
        st.session_state.pop('settings', None)
        st.rerun()

settings = (test_size, n_estimators, n_components, seed)
if st.session_state.get('settings') != settings:
    st.session_state.pop('trained', None)

page = st.radio('Navigate', ['Dataset', 'Training', 'Comparison', 'Prediction'], horizontal=True)

if page == 'Dataset':
    st.subheader('Scikit-learn Wine Dataset')
    st.write(f'{len(X)} samples · {X.shape[1]} features · {len(names)} wine classes')
    st.dataframe(pd.concat([X, y.rename('target')], axis=1), use_container_width=True)
    st.write('Class names:', ', '.join(f'{i}: {name}' for i, name in enumerate(names)))
    st.download_button('Download dataset as CSV', pd.concat([X, y.rename('target')], axis=1).to_csv(index=False), 'wine.csv', 'text/csv')

elif page == 'Training':
    st.subheader('Train both models')
    st.write('Model A: Random Forest on 13 original features. Model B: StandardScaler → PCA → Random Forest.')
    if st.button('Train and evaluate both models', type='primary'):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size / 100, random_state=int(seed), stratify=y)
        before = RandomForestClassifier(n_estimators=n_estimators, random_state=int(seed))
        after = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=n_components)),
            ('forest', RandomForestClassifier(n_estimators=n_estimators, random_state=int(seed)))
        ])
            # 5-Fold Stratified Cross-Validation
           cv = StratifiedKFold(
           n_splits=5,
           shuffle=True,
           random_state=int(seed)
            )

        # Random Forest Before PCA
           cv_before = cross_val_score(
              before,
              X_train,
              y_train,
              cv=cv,
              scoring="accuracy"
            )
        
        # Random Forest After PCA
           cv_after = cross_val_score(
             after,
             X_train,
             y_train,
             cv=cv,
             scoring="accuracy"
        )
        before.fit(X_train, y_train)
        after.fit(X_train, y_train)
               st.session_state.trained = {
            'Before PCA': before,
            'After PCA': after,
            'X_test': X_test,
            'y_test': y_test,
            'cv_before': cv_before,
            'cv_after': cv_after
}
        st.session_state.settings = settings
        st.success('Both models trained successfully! Open Comparison or Prediction.')
    if 'trained' not in st.session_state:
        st.info('Click the training button to begin. Models stay available during this browser session unless settings change.')

elif page == 'Comparison':
    if 'trained' not in st.session_state:
        st.warning('Train the models on the Training page first.')
    else:
        trained = st.session_state.trained
        rows = []
        for label in ['Before PCA', 'After PCA']:
            pred = trained[label].predict(trained['X_test'])
            actual = trained['y_test']
            rows.append({'Model': label, 'Accuracy': accuracy_score(actual, pred), 'Precision (macro)': precision_score(actual, pred, average='macro', zero_division=0), 'Recall (macro)': recall_score(actual, pred, average='macro', zero_division=0), 'F1 (macro)': f1_score(actual, pred, average='macro', zero_division=0)})
        results = pd.DataFrame(rows).set_index('Model')
        st.subheader('Test set performance')
        st.dataframe(results.style.format('{:.3f}'), use_container_width=True)
        st.bar_chart(results)
                # Cross-Validation Results
st.subheader("5-Fold Cross-Validation Results")

cv_before = trained["cv_before"]
cv_after = trained["cv_after"]

cv_results = pd.DataFrame({
    "Fold": [1, 2, 3, 4, 5],
    "Before PCA": cv_before,
    "After PCA": cv_after
})

st.dataframe(cv_results)

# Cross-Validation Comparison Chart
st.subheader("Cross-Validation Accuracy Comparison")

st.line_chart(
    cv_results.set_index("Fold")
)

# Mean and Standard Deviation
st.subheader("Cross-Validation Summary")

summary = pd.DataFrame({
    "Model": [
        "Random Forest Before PCA",
        "Random Forest After PCA"
    ],
    "Mean Accuracy": [
        cv_before.mean(),
        cv_after.mean()
    ],
    "Standard Deviation": [
        cv_before.std(),
        cv_after.std()
    ]
})

st.dataframe(
    summary.style.format({
        "Mean Accuracy": "{:.4f}",
        "Standard Deviation": "{:.4f}"
    })
)    
        st.caption('Macro averages treat each wine class equally. Scores depend on the selected split and settings.')
        for label in ['Before PCA', 'After PCA']:
            st.subheader(f'Confusion matrix: {label}')
            pred = trained[label].predict(trained['X_test'])
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(trained['y_test'], pred, display_labels=names, ax=ax, cmap='Blues', xticks_rotation=30)
            st.pyplot(fig)
            plt.close(fig)
        explained = trained['After PCA'].named_steps['pca'].explained_variance_ratio_.sum()
        st.info(f'PCA retained {explained:.1%} of training-set variance with {n_components} components.')

elif page == 'Prediction':
    if 'trained' not in st.session_state:
        st.warning('Train the models on the Training page first.')
    else:
        st.subheader('Predict a wine class')
        model_name = st.selectbox('Choose model', ['Before PCA', 'After PCA'])
        st.caption('Default values are dataset medians. Replace them with a wine sample’s measurements for a meaningful prediction.')
        with st.form('predict_form'):
            values = {}
            cols = st.columns(2)
            for i, feature in enumerate(X.columns):
                values[feature] = cols[i % 2].number_input(feature, value=float(X[feature].median()), format='%.4f')
            submitted = st.form_submit_button('Predict', type='primary')
        if submitted:
            row = pd.DataFrame([values], columns=X.columns)
            model = st.session_state.trained[model_name]
            prediction = int(model.predict(row)[0])
            probabilities = model.predict_proba(row)[0]
            st.success(f'Predicted wine class: {prediction} ({names[prediction]})')
            st.dataframe(pd.DataFrame({'Wine class': names, 'Probability': probabilities}).style.format({'Probability': '{:.1%}'}), hide_index=True)
