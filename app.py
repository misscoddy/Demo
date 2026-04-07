import gradio as gr
from inference import run_inference

def run():
    reward = run_inference()
    return f"Final Reward: {reward}"

gr.Interface(
    fn=run,
    inputs=[],
    outputs="text",
    title="🚑 Evacuation AI",
    description="Click to run evacuation simulation"
).launch()