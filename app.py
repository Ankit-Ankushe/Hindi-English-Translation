#!/usr/bin/env python3
"""
Hindi-English Voice Translator
A complete voice translation app using MarianMT models and Gradio
"""

import torch
from transformers import MarianMTModel, MarianTokenizer
import gradio as gr
import warnings
import speech_recognition as sr
from gtts import gTTS
import tempfile
import os
import logging
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

class VoiceTranslator:
    def __init__(self):
        """Initialize the Voice Translator with models and recognizer"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Initialize speech recognizer
        self.recognizer = sr.Recognizer()
        
        # Load models
        self._load_models()
    
    def _load_models(self):
        """Load translation models with error handling"""
        try:
            logger.info("Loading Hindi to English model...")
            self.tokenizer_hi_en = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-hi-en")
            self.model_hi_en = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-hi-en").to(self.device)

            logger.info("Loading English to Hindi model...")
            self.tokenizer_en_hi = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
            self.model_en_hi = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-hi").to(self.device)

            logger.info("✅ Models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise

    def transcribe_audio(self, audio_file: str, language: str = "en") -> str:
        """Convert speech to text"""
        try:
            if audio_file is None:
                return "❌ No audio file provided"
            
            # Load audio file
            with sr.AudioFile(audio_file) as source:
                # Adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                audio = self.recognizer.record(source)
            
            # Recognize speech based on language
            if language == "hi":
                text = self.recognizer.recognize_google(audio, language="hi-IN")
            else:
                text = self.recognizer.recognize_google(audio, language="en-US")
            
            logger.info(f"Transcribed: {text}")
            return text
        
        except sr.UnknownValueError:
            return "❌ Sorry, could not understand the audio. Please speak clearly."
        except sr.RequestError as e:
            return f"❌ Error with speech recognition service: {e}"
        except Exception as e:
            logger.error(f"Audio transcription error: {e}")
            return f"❌ Error processing audio: {e}"

    def text_to_speech(self, text: str, language: str = "en") -> Optional[str]:
        """Convert text to speech and return audio file path"""
        try:
            if not text.strip():
                return None
            
            # Clean text for TTS
            clean_text = text.strip()
            if clean_text.startswith("❌") or clean_text.startswith("Error"):
                return None
            
            # Set language for TTS
            lang_code = "hi" if language == "hi" else "en"
            
            # Create TTS object
            tts = gTTS(text=clean_text, lang=lang_code, slow=False)
            
            # Save to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tts.save(temp_file.name)
            
            logger.info(f"Generated TTS audio: {temp_file.name}")
            return temp_file.name
        
        except Exception as e:
            logger.error(f"Text-to-speech error: {e}")
            return None

    def translate_hindi_to_english(self, text: str) -> str:
        """Translate Hindi text to English"""
        if not text.strip():
            return "❌ Please enter some text to translate"
        
        if text.startswith("❌"):
            return "❌ Cannot translate error message"
        
        try:
            inputs = self.tokenizer_hi_en.encode(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=512
            )
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.model_hi_en.generate(
                    inputs, 
                    max_length=512, 
                    num_beams=4, 
                    early_stopping=True,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer_hi_en.pad_token_id
                )
            
            translation = self.tokenizer_hi_en.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"Hindi->English: {text} -> {translation}")
            return translation
        
        except Exception as e:
            logger.error(f"Hindi to English translation error: {e}")
            return f"❌ Error in translation: {str(e)}"

    def translate_english_to_hindi(self, text: str) -> str:
        """Translate English text to Hindi"""
        if not text.strip():
            return "❌ Please enter some text to translate"
        
        if text.startswith("❌"):
            return "❌ Cannot translate error message"
        
        try:
            inputs = self.tokenizer_en_hi.encode(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=512
            )
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.model_en_hi.generate(
                    inputs, 
                    max_length=512, 
                    num_beams=4, 
                    early_stopping=True,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer_en_hi.pad_token_id
                )
            
            translation = self.tokenizer_en_hi.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"English->Hindi: {text} -> {translation}")
            return translation
        
        except Exception as e:
            logger.error(f"English to Hindi translation error: {e}")
            return f"❌ Error in translation: {str(e)}"

    def voice_translate_pipeline(self, audio_file: str, direction: str) -> Tuple[str, str, Optional[str]]:
        """Complete pipeline: Speech -> Text -> Translate -> Speech"""
        if audio_file is None:
            return "❌ No audio provided", "❌ Please record some audio first", None
        
        try:
            logger.info(f"Processing voice translation: {direction}")
            
            # Step 1: Speech to Text
            if direction == "Hindi to English":
                source_lang = "hi"
                target_lang = "en"
            else:
                source_lang = "en"  
                target_lang = "hi"
            
            # Transcribe audio
            transcribed_text = self.transcribe_audio(audio_file, source_lang)
            
            if transcribed_text.startswith("❌"):
                return transcribed_text, "❌ Translation failed due to transcription error", None
            
            # Step 2: Translate
            if direction == "Hindi to English":
                translated_text = self.translate_hindi_to_english(transcribed_text)
            else:
                translated_text = self.translate_english_to_hindi(transcribed_text)
            
            # Step 3: Text to Speech for translation
            audio_file_path = self.text_to_speech(translated_text, target_lang)
            
            return transcribed_text, translated_text, audio_file_path
        
        except Exception as e:
            logger.error(f"Voice translation pipeline error: {e}")
            return f"❌ Error in voice translation: {e}", "❌ Translation failed", None

    def text_translate_with_audio(self, text: str, direction: str) -> Tuple[str, Optional[str]]:
        """Translate text and provide audio output"""
        if not text.strip():
            return "❌ Please enter some text", None
        
        try:
            # Translate text
            if direction == "Hindi to English":
                translated_text = self.translate_hindi_to_english(text)
                target_lang = "en"
            else:
                translated_text = self.translate_english_to_hindi(text)
                target_lang = "hi"
            
            # Generate speech for translation
            audio_file_path = self.text_to_speech(translated_text, target_lang)
            
            return translated_text, audio_file_path
        
        except Exception as e:
            logger.error(f"Text translation error: {e}")
            return f"❌ Error: {e}", None

# Initialize the translator
logger.info("Initializing Voice Translator...")
translator = VoiceTranslator()

# Create Gradio Interfaces
def create_voice_interface():
    """Create voice translation interface"""
    return gr.Interface(
        fn=translator.voice_translate_pipeline,
        inputs=[
            gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="🎤 Record Your Voice",
                format="wav"
            ),
            gr.Radio(
                choices=["Hindi to English", "English to Hindi"],
                label="🔄 Translation Direction",
                value="English to Hindi"
            )
        ],
        outputs=[
            gr.Textbox(label="📝 What You Said", lines=3, show_copy_button=True),
            gr.Textbox(label="🔄 Translation", lines=3, show_copy_button=True),
            gr.Audio(label="🔊 Listen to Translation")
        ],
        title="🎤 Voice Translator",
        description="Speak in Hindi or English, and get instant voice translation!",
        article="💡 **Tips:** Speak clearly and ensure good audio quality for best results.",
        allow_flagging="never"
    )

def create_text_interface():
    """Create text translation interface"""
    return gr.Interface(
        fn=translator.text_translate_with_audio,
        inputs=[
            gr.Textbox(
                lines=4,
                placeholder="Type text to translate...",
                label="📝 Input Text"
            ),
            gr.Radio(
                choices=["Hindi to English", "English to Hindi"],
                label="🔄 Translation Direction",
                value="English to Hindi"
            )
        ],
        outputs=[
            gr.Textbox(label="🔄 Translation", lines=4, show_copy_button=True),
            gr.Audio(label="🔊 Listen to Translation")
        ],
        title="📝 Text Translator with Voice",
        description="Type text and get translation with audio output",
        examples=[
            ["Hello, how are you today?", "English to Hindi"],
            ["नमस्ते, आप कैसे हैं?", "Hindi to English"],
            ["I love programming and artificial intelligence.", "English to Hindi"],
            ["मैं भारत से हूं और मुझे तकनीक पसंद है।", "Hindi to English"],
            ["Where is the nearest restaurant?", "English to Hindi"],
            ["क्या आप मेरी मदद कर सकते हैं?", "Hindi to English"],
            ["Thank you very much for your help!", "English to Hindi"],
            ["आपका दिन शुभ हो।", "Hindi to English"]
        ],
        article="💡 **Tip:** Use Ctrl+Enter to quickly translate text.",
        allow_flagging="never"
    )

# Create the main application
def create_main_app():
    """Create the main tabbed application"""
    
    # Create interfaces
    voice_interface = create_voice_interface()
    text_interface = create_text_interface()
    
    # Create tabbed interface
    demo = gr.TabbedInterface(
        [voice_interface, text_interface],
        ["🎤 Voice Translation", "📝 Text Translation"],
        title="🌐 Complete Hindi-English Voice Translator",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 1200px !important;
        }
        .tab-nav button {
            font-size: 16px !important;
            font-weight: bold !important;
        }
        """
    )
    
    return demo

# Launch the application
if __name__ == "__main__":
    logger.info("🚀 Launching Hindi-English Voice Translator...")
    
    print("\n" + "="*50)
    print("🌐 HINDI-ENGLISH VOICE TRANSLATOR")
    print("="*50)
    print("✅ Features available:")
    print("🎤 Voice-to-voice translation")
    print("📝 Text-to-speech translation")
    print("🔊 Audio output for all translations")
    print("🔄 Bidirectional Hindi ↔ English translation")
    print("="*50)
    
    # Create and launch the app
    app = create_main_app()
    
    # Launch with appropriate settings for HF Spaces
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        show_tips=True,
        enable_queue=True
    )