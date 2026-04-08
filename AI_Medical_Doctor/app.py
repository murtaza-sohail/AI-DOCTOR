import os
import gradio as gr
from brain import analyze_image_with_gemini, analyze_image_with_openai, generate_medical_response, get_image_analysis, get_api_status
from voice import transcribe_audio_groq, generate_audio_response

def process_interaction(audio_file, image_file, text_input, image_model_choice):
    """Main function handling the entire multimodal pipeline."""
    transcribed_text = ""
    image_desc = None
    
    # 1. Process Audio
    if audio_file:
        transcribed_text = transcribe_audio_groq(audio_file)
    elif text_input:
         transcribed_text = text_input
         
    if not transcribed_text:
        return "Please provide audio or text input.", None, "No input detected.", None
        
    # 2. Process Image (if provided)
    if image_file:
        model_pref = "Gemini" if image_model_choice == "Gemini (Recommended)" else "OpenAI"
        image_desc = get_image_analysis(image_file, preferred_model=model_pref)

    # 3. Generate Medical Response
    response_text = generate_medical_response(transcribed_text, image_desc)
    
    # 4. Generate Voice Output
    output_audio_path = "output_response.mp3"
    result_audio = generate_audio_response(response_text, output_audio_path)
    
    return transcribed_text, image_desc, response_text, result_audio

# Gradio UI
with gr.Blocks(title="AI Medical Doctor VoiceBot") as demo:
    gr.Markdown("# 🧑‍⚕️ Multimodal AI Medical Doctor VoiceBot")
    gr.Markdown("Speak to the AI doctor, type your symptoms, or upload an image for analysis.")
    
    with gr.Accordion("API Connectivity Status", open=False):
        status = get_api_status()
        status_text = " | ".join([f"{k}: {'✅' if v else '❌'}" for k, v in status.items()])
        gr.Markdown(f"Current API Status: {status_text}")
    
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Speak your symptoms")
            text_in = gr.Textbox(label="Or type your symptoms here (optional)", placeholder="I have a headache...")
            image_in = gr.Image(type="filepath", label="Upload visual evidence (optional e.g., skin rash, X-ray)")
            image_model = gr.Radio(["Gemini (Recommended)", "OpenAI GPT-4o"], label="Image Analysis Model", value="Gemini (Recommended)")
            submit_btn = gr.Button("Consult Doctor", variant="primary")
            
        with gr.Column():
            transcript_out = gr.Textbox(label="Patient Transcription", interactive=False)
            image_desc_out = gr.Textbox(label="Image Analysis Result", interactive=False)
            doctor_text_out = gr.Textbox(label="Doctor's Diagnosis & Advice", interactive=False, lines=8)
            doctor_audio_out = gr.Audio(label="Doctor's Voice Response", autoplay=True)
            
    # Submissions
    interaction_inputs = [audio_in, image_in, text_in, image_model]
    interaction_outputs = [transcript_out, image_desc_out, doctor_text_out, doctor_audio_out]

    submit_btn.click(
        fn=process_interaction,
        inputs=interaction_inputs,
        outputs=interaction_outputs
    )
    
    # Auto-trigger when microphone recording stops
    audio_in.stop_recording(
        fn=process_interaction,
        inputs=interaction_inputs,
        outputs=interaction_outputs
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())
