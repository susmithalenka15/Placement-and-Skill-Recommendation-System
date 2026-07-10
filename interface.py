
import gradio as gr
from model import predict_placement


def build_demo():
    return gr.Interface(
        fn=predict_placement,
        inputs=[
            gr.Slider(0, 10, step=0.1, label="CGPA"),
            gr.Slider(0, 20, step=1, label="Internships"),
            gr.Slider(0, 20, step=1, label="Projects"),
            gr.Slider(0, 20, step=1, label="Workshops / Certifications"),
            gr.Slider(0, 100, step=1, label="Aptitude Test Score"),
            gr.Slider(1, 10, step=1, label="Soft Skills Rating"),
            gr.Radio([0, 1], label="Extracurricular Activities"),
            gr.Radio([0, 1], label="Placement Training"),
            gr.Slider(0, 100, step=1, label="SSC Marks"),
            gr.Slider(0, 100, step=1, label="HSC Marks"),
        ],
        outputs=[
            gr.Textbox(label="Placement Prediction"),
            gr.Textbox(label="Recommendations"),
        ],
        title="Placement and Skill Recommendation System",
        description="Predict placement chances using Logistic Regression.",
    )


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        share=True,
        inbrowser=True,
        server_name="0.0.0.0",
        server_port=7863,
    )