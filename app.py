"""Gradio GUI for churn prediction: one customer by text, or a CSV upload.

Run: python app.py
"""

import gradio as gr
import pandas as pd

from churn import FEATURES, ChurnPredictor

predictor = ChurnPredictor()


def predict_text(age, tenure, monthly, total, gender, contract, support, internet):
    result = predictor.predict_one(
        {
            "Age": age,
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Gender": gender,
            "ContractType": contract,
            "TechSupport": support,
            "InternetService": internet,
        }
    )
    return (
        f"Prediction: {result['Prediction']}\n"
        f"Churn probability: {result['ChurnProbability']:.1%}\n"
        f"Risk level: {result['Risk']}"
    )


def predict_file(file):
    if file is None:
        return None, "Upload a CSV first."
    try:
        frame = pd.read_csv(file.name)
        result = predictor.predict_frame(frame)
    except Exception as exc:
        return None, f"Could not score that file: {exc}"
    cancelling = int((result["Prediction"] == "Will cancel").sum())
    summary = (
        f"Scored {len(result)} customers: {cancelling} predicted to cancel, "
        f"{len(result) - cancelling} predicted to stay."
    )
    cols = [c for c in ["CustomerID"] + FEATURES if c in result.columns]
    return result[cols + ["ChurnProbability", "Prediction", "Risk"]], summary


with gr.Blocks(title="Netflix Churn Prediction") as demo:
    gr.Markdown(
        "# Netflix Churn Prediction\n"
        "Will this customer stay or cancel? Try one customer, or upload a CSV of many."
    )
    with gr.Tab("One customer"):
        with gr.Row():
            with gr.Column():
                age = gr.Slider(18, 100, value=45, step=1, label="Age")
                tenure = gr.Slider(1, 72, value=12, step=1, label="Tenure (months)")
                monthly = gr.Number(value=89.5, label="Monthly charges ($)")
                total = gr.Number(value=1074.0, label="Total charges ($)")
                gender = gr.Dropdown(["Male", "Female"], value="Female", label="Gender")
                contract = gr.Dropdown(
                    ["Month-to-month", "One year", "Two year"],
                    value="Month-to-month",
                    label="Contract type",
                )
                support = gr.Dropdown(["Yes", "No"], value="No", label="Tech support")
                internet = gr.Dropdown(
                    ["DSL", "Fiber optic", "No"], value="Fiber optic", label="Internet service"
                )
                submit = gr.Button("Submit", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Prediction Result", lines=5)
        submit.click(
            predict_text,
            inputs=[age, tenure, monthly, total, gender, contract, support, internet],
            outputs=output,
        )
    with gr.Tab("Upload CSV"):
        gr.Markdown(
            "CSV columns needed: Age, Tenure, MonthlyCharges, TotalCharges, Gender, "
            "ContractType, TechSupport, InternetService (CustomerID optional)."
        )
        file_input = gr.File(label="Customers CSV", file_types=[".csv"])
        file_submit = gr.Button("Submit", variant="primary")
        file_summary = gr.Textbox(label="Summary")
        file_output = gr.Dataframe(label="Results for every customer")
        file_submit.click(predict_file, inputs=file_input, outputs=[file_output, file_summary])

if __name__ == "__main__":
    demo.launch()
