import math
import joblib
import pandas as pd
import gradio as gr

BUNDLE_PATH = "/content/drive/MyDrive/Insulin_Dosage_Submission_ml/task6_outputs/task6_best_model_bundle.joblib"

bundle = joblib.load(BUNDLE_PATH)
model = bundle["model"]
feature_names = list(bundle["feature_names"])
model_name = bundle.get("model_name", type(model).__name__)
metrics_df = bundle.get("metrics_summary")

def predict(
    carbs, heartrate, steps, cgm_ffill,
    cgm_lag1, cgm_lag3, basal_lag1, basal_lag3,
    bolus_lag1, bolus_lag3, carbs_lag1, carbs_lag3,
    cgm_diff1, bolus_sum_12, hour, day_of_week
):
    h_rad = 2 * math.pi * (hour % 24) / 24
    d_rad = 2 * math.pi * (day_of_week % 7) / 7

    values = {
        "carbs": carbs, "heartrate": heartrate, "steps": steps, "CGM_ffill": cgm_ffill,
        "CGM_ffill_lag1": cgm_lag1, "CGM_ffill_lag3": cgm_lag3,
        "basal_lag1": basal_lag1, "basal_lag3": basal_lag3,
        "bolus_lag1": bolus_lag1, "bolus_lag3": bolus_lag3,
        "carbs_lag1": carbs_lag1, "carbs_lag3": carbs_lag3,
        "CGM_diff1": cgm_diff1, "bolus_sum_12": bolus_sum_12,
        "hour_sin": math.sin(h_rad), "hour_cos": math.cos(h_rad),
        "dow_sin": math.sin(d_rad), "dow_cos": math.cos(d_rad),
    }

    row = pd.DataFrame([[float(values[col]) for col in feature_names]], columns=feature_names)
    pred = max(0.0, float(model.predict(row)[0]))
    return f"{pred:.2f} units"

with gr.Blocks(title="Insulin Bolus Predictor") as demo:
    gr.Markdown(f"# Insulin Bolus Predictor — {model_name}")
    gr.Markdown("⚠️ للأغراض الأكاديمية والبحثية فقط، وليس قرارًا طبيًا.")

    with gr.Row():
        carbs = gr.Number(label="carbs", value=45)
        heartrate = gr.Number(label="heartrate", value=78)
        steps = gr.Number(label="steps", value=20)
        cgm_ffill = gr.Number(label="CGM_ffill", value=145)

    with gr.Row():
        cgm_lag1 = gr.Number(label="CGM_ffill_lag1", value=142)
        cgm_lag3 = gr.Number(label="CGM_ffill_lag3", value=138)
        basal_lag1 = gr.Number(label="basal_lag1", value=1.0)
        basal_lag3 = gr.Number(label="basal_lag3", value=1.0)

    with gr.Row():
        bolus_lag1 = gr.Number(label="bolus_lag1", value=0.0)
        bolus_lag3 = gr.Number(label="bolus_lag3", value=0.0)
        carbs_lag1 = gr.Number(label="carbs_lag1", value=0.0)
        carbs_lag3 = gr.Number(label="carbs_lag3", value=0.0)

    with gr.Row():
        cgm_diff1 = gr.Number(label="CGM_diff1", value=3.0)
        bolus_sum_12 = gr.Number(label="bolus_sum_12", value=0.0)
        hour = gr.Slider(0, 23, value=12, step=1, label="Hour (0-23)")
        day_of_week = gr.Slider(0, 6, value=0, step=1, label="Day (0=Mon..6=Sun)")

    btn = gr.Button("Predict", variant="primary")
    output = gr.Textbox(label="Predicted Bolus")

    btn.click(
        predict,
        inputs=[
            carbs, heartrate, steps, cgm_ffill,
            cgm_lag1, cgm_lag3, basal_lag1, basal_lag3,
            bolus_lag1, bolus_lag3, carbs_lag1, carbs_lag3,
            cgm_diff1, bolus_sum_12, hour, day_of_week
        ],
        outputs=output,
    )

    if metrics_df is not None:
        with gr.Accordion("Task 6 Model Metrics", open=False):
            gr.Dataframe(metrics_df)

demo.launch(share=True)
