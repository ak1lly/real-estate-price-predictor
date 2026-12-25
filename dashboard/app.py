"""Interactive real-estate regression dashboard. Start with: streamlit run dashboard/app.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from real_estate_ml.dashboard_utils import (prepare_housing_data, split_housing_data,
                             fit_and_evaluate, coefficient_table)
from real_estate_ml.polynomial_cv import cross_validate_polynomial
from real_estate_ml.dashboard_utils import FEATURES

st.set_page_config(page_title='Real Estate ML Lab', page_icon='🏠', layout='wide')
st.title('Real Estate ML Lab')
st.caption('Linear, Ridge and Lasso regression implemented from scratch • Ames housing prices in USD')

st.sidebar.header('Data')
upload = st.sidebar.file_uploader('Upload Kaggle Ames train.csv', type=['csv'])
local_file = Path('data/train.csv')
if upload is not None:
    try:
        source = pd.read_csv(upload)
    except Exception as exc:
        st.error(f'Could not read uploaded CSV: {exc}')
        st.stop()
elif local_file.exists():
    source = pd.read_csv(local_file)
    st.sidebar.success('Using data/train.csv')
else:
    st.info('Download the Kaggle House Prices dataset and upload its **train.csv** in the sidebar, or save it at `data/train.csv`. This dashboard needs actual labelled housing data.')
    st.link_button('Open Kaggle dataset', 'https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data')
    st.stop()

try:
    housing = prepare_housing_data(source)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.header('Model settings')
model_name = st.sidebar.selectbox('Regression model', ['Linear', 'Ridge', 'Lasso'], index=1)
degree = st.sidebar.slider('Polynomial degree', 1, 3, 2)
alpha = None
if model_name != 'Linear':
    choices = ([0.001, 0.01, 0.1, 1.0, 10.0, 100.0] if model_name == 'Ridge'
               else [1.0, 10.0, 100.0, 1000.0, 5000.0])
    alpha = st.sidebar.select_slider('Regularization strength (alpha)', options=choices,
                                     value=1.0 if model_name == 'Ridge' else 100.0)
seed = st.sidebar.number_input('Split random seed', 0, 100000, 42)
st.sidebar.caption('80% training / 20% held-out test; all preprocessing is fitted on training data only.')

try:
    evaluation = fit_and_evaluate(housing, model=model_name, degree=degree, alpha=alpha, seed=int(seed))
except (ValueError, np.linalg.LinAlgError) as exc:
    st.error(f'Training failed: {exc}')
    st.stop()

pipeline = evaluation['pipeline']
y_test = evaluation['y_test']
pred = evaluation['predictions']
metrics = evaluation['metrics']

st.subheader('Held-out test performance')
cols = st.columns(4)
cols[0].metric('MAE', f"${metrics['MAE']:,.0f}")
cols[1].metric('RMSE', f"${metrics['RMSE']:,.0f}")
cols[2].metric('R²', f"{metrics['R2']:.3f}")
cols[3].metric('Polynomial features', len(pipeline.get_feature_names_out()))
st.caption('These are test-set metrics for the currently selected configuration, not cross-validation scores. To compare configurations fairly, choose settings using CV and reserve test evaluation for the final choice.')

tab1, tab2, tab3, tab4 = st.tabs(['Diagnostics', 'Predict a property', 'Features', 'Cross-validation'])
with tab1:
    left, right = st.columns(2)
    lo = float(min(y_test.min(), pred.min()))
    hi = float(max(y_test.max(), pred.max()))
    with left:
        fig = px.scatter(x=y_test, y=pred, labels={'x': 'Actual sale price ($)', 'y': 'Predicted price ($)'}, title='Actual vs predicted')
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', name='Perfect prediction', line=dict(dash='dash')))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        residuals = y_test - pred
        fig = px.scatter(x=pred, y=residuals, labels={'x': 'Predicted sale price ($)', 'y': 'Actual − predicted ($)'}, title='Residuals')
        fig.add_hline(y=0, line_dash='dash')
        st.plotly_chart(fig, use_container_width=True)
    fig = px.histogram(x=y_test - pred, nbins=35, labels={'x': 'Actual − predicted ($)'}, title='Residual distribution')
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.write('Change the property features to see the prediction from the selected trained model.')
    sample = housing[FEATURES]
    fields = st.columns(3)
    values = []
    labels = {
        'GrLivArea': 'Living area (sq ft)', 'OverallQual': 'Overall quality (1–10)',
        'BedroomAbvGr': 'Bedrooms above ground', 'FullBath': 'Full bathrooms',
        'GarageCars': 'Garage capacity (cars)', 'YearBuilt': 'Year built'
    }
    for i, name in enumerate(FEATURES):
        low = float(sample[name].min())
        high = float(sample[name].max())
        default = float(sample[name].median())
        with fields[i % 3]:
            if name == 'OverallQual':
                v = st.slider(labels[name], min_value=1, max_value=10, value=int(default))
            elif name in ('BedroomAbvGr', 'FullBath', 'GarageCars', 'YearBuilt'):
                v = st.number_input(labels[name], min_value=0 if name != 'YearBuilt' else 1800,
                                    max_value=max(int(high), 2026) if name == 'YearBuilt' else max(int(high), 20),
                                    value=int(default), step=1)
            else:
                v = st.number_input(labels[name], min_value=0.0,
                                    value=default, step=100.0)
            values.append(float(v))
    price = float(pipeline.predict(np.array(values).reshape(1, -1))[0])
    st.metric('Estimated sale price (USD)', f'${price:,.0f}')
    st.caption('A model estimate, not a professional appraisal. Ames sales data is historical and is not representative of current markets elsewhere.')
    if any(v < sample[name].min() or v > sample[name].max() for name, v in zip(FEATURES, values)):
        st.warning('At least one feature is outside the training data range; extrapolated predictions may be unreliable.')

with tab3:
    coefficients = coefficient_table(pipeline)
    top = coefficients.head(15).sort_values('Absolute')
    fig = px.bar(top, x='Coefficient', y='Feature', orientation='h', title='Largest standardized polynomial coefficients')
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(coefficients.drop(columns=['Absolute']), use_container_width=True, hide_index=True)
    st.caption('Coefficients describe the standardized expanded-feature model, not causal effects. Correlated terms can make rankings unstable.')
    if model_name == 'Lasso':
        st.write(f"Lasso set **{int(np.sum(np.abs(pipeline.model_.coef_) < 1e-8))}** of {len(pipeline.model_.coef_)} coefficients to zero (tolerance 1e-8).")
        if not pipeline.model_.converged_:
            st.warning('Lasso reached its iteration limit; consider a larger alpha or a simpler polynomial degree.')

with tab4:
    st.write('Run five-fold CV on the **training subset only** for the currently selected configuration. Every fold refits feature expansion and normalization.')
    if st.button('Run 5-fold cross-validation', type='primary'):
        with st.spinner('Training the five folds...'):
            X_train, _, y_train, _ = split_housing_data(housing, seed=int(seed))
            cv = cross_validate_polynomial(X_train, y_train, model=model_name,
                                           degree=degree, alpha=alpha, k=5, seed=int(seed))
        st.metric('Mean validation RMSE', f"${cv['mean_rmse']:,.0f}")
        fold_df = pd.DataFrame(cv['folds'])
        fold_df.insert(0, 'Fold', range(1, len(fold_df) + 1))
        st.dataframe(fold_df, use_container_width=True, hide_index=True)
        fig = px.bar(fold_df, x='Fold', y='RMSE', title='Validation RMSE per fold')
        st.plotly_chart(fig, use_container_width=True)
    st.caption('For a rigorous model comparison, select degree and alpha by CV before reviewing final test-set metrics. CLI model selection: python scripts/train_polynomial_housing.py data/train.csv')
