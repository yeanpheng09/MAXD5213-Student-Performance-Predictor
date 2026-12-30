"""MAXD 5213 academic Streamlit demonstration; no on-demand retraining."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from prediction import ARTIFACTS, load_assets, predict_and_explain, prepare_input
from train_model import DATA, CLASSES, split_data

st.set_page_config(page_title='Student Outcome | MAXD 5213', page_icon='🎓', layout='wide')


@st.cache_resource

def get_model():
    return load_assets()


@st.cache_data

def get_data():
    df = pd.read_csv(DATA, sep=';', encoding='utf-8-sig')
    df.columns = df.columns.str.replace(r'\s+', ' ', regex=True).str.strip()
    return df


@st.cache_data

def get_evaluations():
    return (
        pd.read_csv(ARTIFACTS / 'cv_results.csv'),
        pd.read_csv(ARTIFACTS / 'holdout_metrics.csv'),
        pd.read_csv(ARTIFACTS / 'class_metrics.csv'),
        pd.read_csv(ARTIFACTS / 'global_shap.csv'),
    )


def section_title(title, details):
    st.subheader(title)
    st.caption(details)


def show_prediction(result):
    a, b = st.columns([1, 2])
    with a:
        st.metric('Predicted outcome', result['predicted_class'])
        st.caption('Predicted category, not an observed or confirmed outcome.')
    with b:
        probs = pd.DataFrame({'Outcome': CLASSES, 'Estimated probability':
                             [result['probabilities'][c] for c in CLASSES]})
        fig = px.bar(probs, x='Estimated probability', y='Outcome', orientation='h',
                     color='Outcome', color_discrete_map={'Dropout': '#D95D55',
                                                          'Enrolled': '#E4B24F', 'Graduate': '#087D83'},
                     range_x=[0, 1], text='Estimated probability')
        fig.update_traces(texttemplate='%{x:.1%}', textposition='outside', cliponaxis=False)
        fig.update_layout(height=245, showlegend=False, yaxis={'categoryorder':'array', 'categoryarray':list(reversed(CLASSES))},
                          margin=dict(l=5, r=30, t=8, b=8))
        st.plotly_chart(fig, width='stretch')
    st.info('Probabilities are model scores and have not been calibrated. They are NOT a confirmed '
            'individual risk assessment and must not trigger automated student decisions.')


def show_local_explanation(result, meta, input_row, class_name):
    i = CLASSES.index(class_name)
    values = result['contributions'][i]
    tab = pd.DataFrame({'Feature': meta['features'], 'Feature value': input_row.iloc[0].values,
                        'SHAP (raw margin)': values})
    tab['Magnitude'] = tab['SHAP (raw margin)'].abs()
    important = tab.sort_values('Magnitude', ascending=False).head(12).sort_values('SHAP (raw margin)')
    fig = px.bar(important, x='SHAP (raw margin)', y='Feature', orientation='h',
                 color='SHAP (raw margin)', color_continuous_scale=['#D95D55', '#E8EBEF', '#087D83'],
                 color_continuous_midpoint=0, hover_data=['Feature value'])
    fig.update_layout(coloraxis_showscale=False, height=500, margin=dict(l=5, r=15, t=10, b=5))
    st.plotly_chart(fig, width='stretch')
    st.caption(f"{class_name} raw class margin = baseline ({result['bias'][i]:+.3f}) + "
               f"feature contributions = {result['margins'][i]:+.3f}. Positive bars increase "
               'that class margin; negative bars decrease it. These are NOT probability-point '
               'changes and do not establish causation. Competing class margins determine the probability.')
    with st.expander('Inspect all 36 feature contributions'):
        st.dataframe(tab.drop(columns='Magnitude').sort_values('SHAP (raw margin)', key=abs, ascending=False),
                     hide_index=True, width='stretch')


def prediction_page(model, meta, df):
    section_title('Student prediction & individual explanation',
                  'Load one historical held-out example, optionally edit its 36 inputs, and classify its end-of-first-year profile.')
    _, test_x, _, test_y = split_data(df)
    example_ids = test_x.index.tolist()
    default_id = 2340 if 2340 in example_ids else example_ids[0]
    chosen_id = st.selectbox('Example record (anonymous UCI CSV row index; never used for model training)',
                             options=example_ids, index=example_ids.index(default_id),
                             format_func=lambda i: f'Example {i} · held-out student')
    st.caption('The selected record belongs to the original untouched 20% test partition. '
               'It is an example, not a new or locally collected student.')
    original = test_x.loc[chosen_id]
    with st.form('student_inputs'):
        st.markdown('**Edit the student profile**')
        st.caption('UCI categorical fields are shown as their original numeric codes. '
                   'No category renaming or recoding is applied to the model.')
        edited = {}
        for group, fields in meta['feature_groups'].items():
            with st.expander(f'{group} · {len(fields)} fields', expanded=(group == 'Academic')):
                cols = st.columns(2)
                for pos, name in enumerate(fields):
                    schema = meta['fields'][name]
                    value = original[name]
                    with cols[pos % 2]:
                        if schema['type'] == 'category':
                            allowed = schema['codes']
                            edited[name] = st.selectbox(name, allowed, index=allowed.index(int(value)), key=f'edit_{chosen_id}_{name}',
                                                        help='Original UCI integer-coded category. Do not interpret it as a continuous quantity.')
                        elif schema['type'] == 'integer':
                            edited[name] = st.number_input(name, min_value=int(schema['min']),
                                                           max_value=int(schema['max']), value=int(value),
                                                           step=1, key=f'edit_{chosen_id}_{name}')
                        else:
                            edited[name] = st.number_input(name, min_value=float(schema['min']),
                                                           max_value=float(schema['max']), value=float(value),
                                                           step=0.1, format='%.3f', key=f'edit_{chosen_id}_{name}')
        submitted = st.form_submit_button('Predict student outcome', type='primary', width='stretch')
    if submitted:
        try:
            row = prepare_input(edited, meta)
            result = predict_and_explain(model, meta, row)
        except (ValueError, KeyError) as exc:
            st.error(f'Unable to predict: {exc}')
            return
        changed = sum(float(edited[f]) != float(original[f]) for f in meta['features'])
        st.session_state['last_prediction'] = {
            'result': result, 'row': row, 'example_id': chosen_id, 'changed': changed,
            'true_label': CLASSES[int(test_y.loc[chosen_id])] if not changed else None,
        }
        # A new prediction resets the class explanation to the predicted outcome.
        st.session_state['explained_class'] = result['predicted_class']
    previous = st.session_state.get('last_prediction')
    if previous:
        st.caption(f"Prediction generated from held-out example {previous['example_id']} "
                   f"with {previous['changed']} of 36 inputs edited.")
        if previous['example_id'] != chosen_id:
            st.info('The profile selection has changed. Results below belong to the previous '
                    'example; click **Predict student outcome** to refresh.')
        if previous['true_label'] is not None:
            st.caption(f"Actual historical dataset label: **{previous['true_label']}**. "
                       'This label is not an input to the predictor.')
        else:
            st.caption('This is an edited hypothetical profile. Its actual outcome is unknown; '
                       'the historical example label is no longer applicable.')
        show_prediction(previous['result'])
        st.subheader('Why did the model assign these scores?')
        choice = st.selectbox('Explain a class', CLASSES, key='explained_class')
        show_local_explanation(previous['result'], meta, previous['row'], choice)
    else:
        st.info('Set or review the profile above, then click **Predict student outcome**.')


def global_page(meta):
    section_title('Explainable AI · global patterns',
                  'Reused native TreeSHAP results across 180 reproducibly sampled held-out records (seed 42).')
    imp = get_evaluations()[3]
    cls = st.selectbox('Choose outcome class for global importance', CLASSES, key='global_class')
    table = imp.sort_values(cls, ascending=False).head(15).sort_values(cls)
    chart = px.bar(table, x=cls, y='Feature', orientation='h', color_discrete_sequence=['#087D83'])
    chart.update_layout(xaxis_title='Mean absolute SHAP · raw class-margin units',
                        height=560, margin=dict(l=8, r=5, t=10, b=10))
    st.plotly_chart(chart, width='stretch')
    st.caption('Importance is the mean absolute contribution for a class, not causal importance. '
               'The same fields may contribute differently across outcome classes. '
               'Categorical codes were used numerically in the original dissertation model.')
    grouped = []
    index = imp.set_index('Feature')
    for group, fields in meta['feature_groups'].items():
        grouped.append({'Group': group, 'Mean |SHAP| per feature': float(index.loc[fields, cls].mean()),
                        'Feature count': len(fields)})
    st.subheader('Feature families')
    st.dataframe(pd.DataFrame(grouped), hide_index=True, width='stretch')
    st.caption('Mean per feature avoids treating a larger feature family as automatically more important.')


def performance_page(meta):
    section_title('Model performance & limitations',
                  'Original protocol reproduced from Google Colab: five-fold training CV followed by one untouched test set.')
    cv, holdout, class_table, _ = get_evaluations()
    st.markdown('**Model selected exclusively by training cross-validation macro-F1:** XGBoost')
    st.dataframe(cv[['Model', 'CV f1_macro mean', 'CV f1_macro std', 'CV accuracy mean']].style.format({
        'CV f1_macro mean': '{:.2%}', 'CV f1_macro std': '{:.4f}', 'CV accuracy mean': '{:.2%}'}),
                 hide_index=True, width='stretch')
    st.markdown('**Independent held-out test metrics (885 historical records)**')
    metric_cols = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1']
    st.dataframe(holdout[['Model'] + metric_cols].style.format({m: '{:.2%}' for m in metric_cols}),
                 hide_index=True, width='stretch')
    selected = class_table[class_table['Model'] == 'XGBoost']
    st.subheader('XGBoost outcome recall')
    fig = px.bar(selected, x='Class', y='recall', color='Class', text='recall',
                 color_discrete_map={'Dropout': '#D95D55', 'Enrolled': '#E4B24F', 'Graduate': '#087D83'},
                 range_y=[0, 1])
    fig.update_traces(texttemplate='%{y:.1%}', textposition='outside')
    fig.update_layout(showlegend=False, height=310)
    st.plotly_chart(fig, width='stretch')
    matrix = pd.read_csv(ARTIFACTS / 'confusion_xgboost.csv', index_col=0)
    st.subheader('XGBoost test confusion matrix')
    heatmap = go.Figure(data=go.Heatmap(z=matrix.values, x=CLASSES, y=CLASSES,
                                       text=matrix.values, texttemplate='%{text}',
                                       colorscale='Blues', hoverongaps=False))
    heatmap.update_layout(xaxis_title='Predicted', yaxis_title='Actual', height=370,
                          yaxis_autorange='reversed', margin=dict(l=10, r=20, t=15, b=10))
    st.plotly_chart(heatmap, width='stretch')
    enrolled_recall = float(selected.set_index('Class').loc['Enrolled', 'recall'])
    st.warning(f'Enrolled remains difficult to identify ({enrolled_recall:.2%} in this rebuilt model; '
               'the dissertation reported 43.40%). No external validation, probability calibration, '
               'fairness assessment or production monitoring has been completed. '
               'Do not deploy as an automated intervention tool.')
    st.caption('Reproduction note: the original dissertation reported XGBoost CV macro-F1 70.19%, '
               'test accuracy 76.72% and test macro-F1 70.05%. This package was retrained under '
               'the package versions listed below; XGBoost 3.1.2 produced different scores. '
               'Figures above describe the included model artifact, not the dissertation model.')
    with st.expander('Reproducibility details and model card'):
        st.markdown(f"""
- **Intended purpose:** Academic demonstration of end-of-first-year outcome classification.
- **Prediction targets:** Dropout / Enrolled / Graduate; not final grade or graduation probability guaranteed in practice.
- **Model:** XGBoost multiclass with 220 estimators, max depth 5, learning rate 0.06; fixed seed 42.
- **Data:** Public historical UCI higher-education dataset; {sum(meta['class_counts'].values()):,} records; 36 input fields.
- **Partition:** {meta['train_count']:,} training, {meta['test_count']:,} test; stratified 80/20.
- **Selection:** Same five stratified CV folds; highest training-CV macro-F1. No test-set-driven model selection.
- **Explainability:** Native XGBoost TreeSHAP; raw class margins (logits), not probabilities.
- **Constraints:** Full first- and second-semester data must exist. Historical single-context data; uncertain generalization.
- **Safeguards:** Research/demo only; decisions require human expertise, local validation and equity checks.
- **Deployment:** GitHub + Streamlit Community Cloud planned, not part of this local deliverable.
""")
        st.json(meta['versions'])


def main():
    st.title('🎓 Student Academic Performance Predictor')
    st.caption('MAXD 5213 · Explainable ML research prototype · Adapted from the Master’s dissertation')
    st.info('**Academic demonstration only.** The model estimates Dropout, Enrolled or Graduate '
            'using information available at the **end of the first academic year**. '
            'This is not an admission-time tool or a validated institutional alert system.')
    try:
        model, meta = get_model()
        df = get_data()
        if list(df.drop(columns='Target').columns) != meta['features']:
            raise ValueError('CSV schema is inconsistent with the trained model')
        sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
        if sha != meta['dataset_sha256']:
            raise ValueError('Dataset checksum differs from the training source')
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        st.error(f'Project artifacts are missing or inconsistent: {exc}. Run `python train_model.py` locally.')
        st.stop()
    choice = st.sidebar.radio('Explore the system', ['Student prediction', 'Global explainability', 'Model performance'])
    st.sidebar.caption('UCI data · 4,424 anonymous records · 36 predictors')
    st.sidebar.caption('CV-selected XGBoost · training seed 42')
    if choice == 'Student prediction':
        prediction_page(model, meta, df)
    elif choice == 'Global explainability':
        global_page(meta)
    else:
        performance_page(meta)
    st.divider()
    st.caption('Source: UCI “Predict Students’ Dropout and Academic Success” dataset; original dissertation '
               'and Google Colab code. Associations and SHAP attributions are not causal claims.')


if __name__ == '__main__':
    main()
