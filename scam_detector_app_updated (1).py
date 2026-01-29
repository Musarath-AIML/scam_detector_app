import streamlit as st
import boto3
import json
import base64
import wave
import io
import time
from datetime import datetime
import uuid
from decimal import Decimal
from mutagen.mp3 import MP3
import subprocess
import tempfile
import os
import numpy as np
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Scam Call Detector",
    page_icon="🔒",
    layout="wide"
)

# Custom CSS for professional dark grey theme
st.markdown("""
<style>
    /* Main background and colors */
    .stApp {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #e0e0e0 !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px;
    }
    
    /* Metric cards */
    [data-testid="stMetricValue"] {
        color: #00d9ff !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #b0b0b0 !important;
        font-size: 14px !important;
        font-weight: 500 !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #2a2a2a !important;
        border: 1px solid #404040 !important;
        border-radius: 8px !important;
        color: #e0e0e0 !important;
        font-weight: 600 !important;
    }
    
    .streamlit-expanderHeader:hover {
        background-color: #333333 !important;
        border-color: #505050 !important;
    }
    
    .streamlit-expanderContent {
        background-color: #242424 !important;
        border: 1px solid #404040 !important;
        border-top: none !important;
        border-radius: 0 0 8px 8px !important;
    }
    
    /* Info, success, warning, error boxes */
    .stAlert {
        background-color: #2a2a2a !important;
        border-radius: 8px !important;
        border-left: 4px solid !important;
        padding: 1rem !important;
    }
    
    [data-baseweb="notification"] {
        background-color: #2a2a2a !important;
        border-radius: 8px !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: #2a2a2a !important;
        border: 2px dashed #505050 !important;
        border-radius: 8px !important;
        padding: 2rem !important;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #00d9ff !important;
        background-color: #303030 !important;
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background-color: #00d9ff !important;
    }
    
    /* Divider */
    hr {
        border-color: #404040 !important;
        margin: 2rem 0 !important;
    }
    
    /* Text colors */
    p, span, div {
        color: #c0c0c0 !important;
    }
    
    /* Column borders */
    [data-testid="column"] {
        background-color: transparent !important;
    }
    
    /* Caption text */
    .caption {
        color: #808080 !important;
        font-size: 0.85rem !important;
    }
    
    /* Audio player */
    audio {
        width: 100% !important;
        filter: invert(0.9) hue-rotate(180deg) !important;
    }
    
    /* Success boxes - green accent */
    .element-container:has(.stSuccess) {
        background-color: rgba(0, 204, 136, 0.1) !important;
        border-left: 4px solid #00cc88 !important;
        border-radius: 8px !important;
    }
    
    /* Error boxes - red accent */
    .element-container:has(.stError) {
        background-color: rgba(255, 75, 75, 0.1) !important;
        border-left: 4px solid #ff4b4b !important;
        border-radius: 8px !important;
    }
    
    /* Warning boxes - yellow accent */
    .element-container:has(.stWarning) {
        background-color: rgba(255, 196, 0, 0.1) !important;
        border-left: 4px solid #ffc400 !important;
        border-radius: 8px !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #00d9ff !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #404040 0%, #2a2a2a 100%) !important;
        color: #e0e0e0 !important;
        border: 1px solid #505050 !important;
        border-radius: 8px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        background: linear-gradient(135deg, #505050 0%, #3a3a3a 100%) !important;
        box-shadow: 0 4px 12px rgba(80, 80, 80, 0.4) !important;
        border-color: #606060 !important;
    }
    
    /* Code blocks */
    code {
        background-color: #1a1a1a !important;
        color: #00d9ff !important;
        padding: 0.2rem 0.4rem !important;
        border-radius: 4px !important;
        font-family: 'Monaco', 'Menlo', monospace !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'transcription_chunks' not in st.session_state:
    st.session_state.transcription_chunks = []
if 'scam_results' not in st.session_state:
    st.session_state.scam_results = []
if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if 'tables_created' not in st.session_state:
    st.session_state.tables_created = False
if 'chart_data' not in st.session_state:
    st.session_state.chart_data = {'chunks': [], 'synthetic_scores': [], 'scam_scores': []}

CHUNK_DURATION = 4.0
OVERLAP = 0.5

# AWS Configuration
@st.cache_resource
def get_aws_clients():
    """Initialize AWS clients"""
    bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
    sagemaker_runtime = boto3.client('sagemaker-runtime', region_name='us-east-1')
    dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
    transcribe_client = boto3.client('transcribe', region_name='us-east-1')
    return bedrock_runtime, sagemaker_runtime, dynamodb, transcribe_client

def check_and_create_tables(dynamodb):
    """Check if tables exist and create them on first run"""
    if st.session_state.tables_created:
        return True
    
    existing_tables = [table.name for table in dynamodb.tables.all()]
    tables_to_create = {
        'ScamCallSessions': not ('ScamCallSessions' in existing_tables),
        'ScamClassifications': not ('ScamClassifications' in existing_tables),
        'SyntheticAudioResults': not ('SyntheticAudioResults' in existing_tables)
    }
    
    if not any(tables_to_create.values()):
        st.session_state.tables_created = True
        return True
    
    try:
        if tables_to_create['ScamCallSessions']:
            with st.spinner("Creating ScamCallSessions table..."):
                table = dynamodb.create_table(
                    TableName='ScamCallSessions',
                    KeySchema=[
                        {'AttributeName': 'session_id', 'KeyType': 'HASH'}
                    ],
                    AttributeDefinitions=[
                        {'AttributeName': 'session_id', 'AttributeType': 'S'}
                    ],
                    BillingMode='PAY_PER_REQUEST'
                )
                table.meta.client.get_waiter('table_exists').wait(TableName='ScamCallSessions')
                st.success("✅ Created ScamCallSessions table")
        
        if tables_to_create['ScamClassifications']:
            with st.spinner("Creating ScamClassifications table..."):
                table = dynamodb.create_table(
                    TableName='ScamClassifications',
                    KeySchema=[
                        {'AttributeName': 'classification_id', 'KeyType': 'HASH'}
                    ],
                    AttributeDefinitions=[
                        {'AttributeName': 'classification_id', 'AttributeType': 'S'},
                        {'AttributeName': 'session_id', 'AttributeType': 'S'}
                    ],
                    GlobalSecondaryIndexes=[
                        {
                            'IndexName': 'SessionIndex',
                            'KeySchema': [
                                {'AttributeName': 'session_id', 'KeyType': 'HASH'}
                            ],
                            'Projection': {'ProjectionType': 'ALL'}
                        }
                    ],
                    BillingMode='PAY_PER_REQUEST'
                )
                table.meta.client.get_waiter('table_exists').wait(TableName='ScamClassifications')
                st.success("✅ Created ScamClassifications table")
        
        if tables_to_create['SyntheticAudioResults']:
            with st.spinner("Creating SyntheticAudioResults table..."):
                table = dynamodb.create_table(
                    TableName='SyntheticAudioResults',
                    KeySchema=[
                        {'AttributeName': 'result_id', 'KeyType': 'HASH'}
                    ],
                    AttributeDefinitions=[
                        {'AttributeName': 'result_id', 'AttributeType': 'S'},
                        {'AttributeName': 'session_id', 'AttributeType': 'S'}
                    ],
                    GlobalSecondaryIndexes=[
                        {
                            'IndexName': 'SessionIndex',
                            'KeySchema': [
                                {'AttributeName': 'session_id', 'KeyType': 'HASH'}
                            ],
                            'Projection': {'ProjectionType': 'ALL'}
                        }
                    ],
                    BillingMode='PAY_PER_REQUEST'
                )
                table.meta.client.get_waiter('table_exists').wait(TableName='SyntheticAudioResults')
                st.success("✅ Created SyntheticAudioResults table")
        
        st.session_state.tables_created = True
        return True
            
    except Exception as e:
        st.error(f"Error creating tables: {str(e)}")
        return False

def store_call_session(dynamodb, session_id, audio_filename, audio_duration):
    """Store call session information in DynamoDB"""
    table = dynamodb.Table('ScamCallSessions')
    
    try:
        table.put_item(
            Item={
                'session_id': session_id,
                'audio_filename': audio_filename,
                'audio_duration': Decimal(str(audio_duration)),
                'timestamp': datetime.now().isoformat(),
                'status': 'processing',
                'created_at': datetime.now().isoformat()
            }
        )
        return True
    except Exception as e:
        st.error(f"Error storing session: {str(e)}")
        return False

def update_call_session_status(dynamodb, session_id, status, summary=None):
    """Update call session status"""
    table = dynamodb.Table('ScamCallSessions')
    
    try:
        update_expr = "SET #status = :status, updated_at = :updated_at"
        expr_values = {
            ':status': status,
            ':updated_at': datetime.now().isoformat()
        }
        expr_names = {'#status': 'status'}
        
        if summary:
            update_expr += ", total_chunks = :total_chunks, scam_count = :scam_count, safe_count = :safe_count, uncertain_count = :uncertain_count"
            expr_values.update({
                ':total_chunks': summary['total_chunks'],
                ':scam_count': summary['scam_count'],
                ':safe_count': summary['safe_count'],
                ':uncertain_count': summary['uncertain_count']
            })
        
        table.update_item(
            Key={'session_id': session_id},
            UpdateExpression=update_expr,
            ExpressionAttributeValues=expr_values,
            ExpressionAttributeNames=expr_names
        )
        return True
    except Exception as e:
        st.error(f"Error updating session: {str(e)}")
        return False

def store_scam_classification(dynamodb, session_id, chunk_number, classification, reason, text_snippet, chunk_timestamp):
    """Store scam classification result with chunk info in DynamoDB"""
    table = dynamodb.Table('ScamClassifications')
    
    classification_id = f"{session_id}_{chunk_number}"
    
    try:
        table.put_item(
            Item={
                'classification_id': classification_id,
                'session_id': session_id,
                'chunk_number': chunk_number,
                'classification': classification,
                'reason': reason,
                'text_snippet': text_snippet,
                'chunk_timestamp': chunk_timestamp,
                'timestamp': datetime.now().isoformat(),
                'created_at': datetime.now().isoformat()
            }
        )
        return True
    except Exception as e:
        st.error(f"Error storing classification: {str(e)}")
        return False

def store_synthetic_result(dynamodb, session_id, chunk_number, synthetic_result, audio_filename, chunk_duration):
    """Store synthetic audio detection result with audio metadata in DynamoDB"""
    table = dynamodb.Table('SyntheticAudioResults')
    
    result_id = f"{session_id}_{chunk_number}"
    
    try:
        predictions = synthetic_result.get('predictions', [])
        final_classification = 'Unknown'
        probabilities = {}
        
        if predictions:
            pred = predictions[0]
            final_classification = pred.get('final_classification', 'Unknown')
            pair_probs = pred.get('pair_probabilities', [])
            if pair_probs:
                probabilities = pair_probs[0]
        
        table.put_item(
            Item={
                'result_id': result_id,
                'session_id': session_id,
                'chunk_number': chunk_number,
                'final_classification': final_classification,
                'probabilities': json.dumps(probabilities),
                'audio_filename': audio_filename,
                'chunk_duration': Decimal(str(chunk_duration)),
                'raw_result': json.dumps(synthetic_result),
                'timestamp': datetime.now().isoformat(),
                'created_at': datetime.now().isoformat()
            }
        )
        return True
    except Exception as e:
        st.error(f"Error storing synthetic result: {str(e)}")
        return False

def extract_audio_chunk(audio_bytes, start_time, end_time, sample_rate, audio_format):
    """Extract a specific chunk of audio for synthetic detection (returns both wav bytes and float32 array)"""
    try:
        with wave.open(io.BytesIO(audio_bytes), 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sampwidth = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            
            start_frame = int(start_time * framerate)
            end_frame = int(end_time * framerate)
            
            wav_file.setpos(start_frame)
            frames = wav_file.readframes(end_frame - start_frame)
        
        audio_array = np.frombuffer(frames, dtype=np.int16)
        audio_float32 = audio_array.astype(np.float32) / 32768.0
        
        chunk_io = io.BytesIO()
        with wave.open(chunk_io, 'wb') as chunk_wav:
            chunk_wav.setnchannels(n_channels)
            chunk_wav.setsampwidth(sampwidth)
            chunk_wav.setframerate(framerate)
            chunk_wav.writeframes(frames)
        
        chunk_wav_bytes = chunk_io.getvalue()
        return audio_float32, chunk_wav_bytes
        
    except Exception as e:
        st.warning(f"Could not extract audio chunk (time: {start_time:.1f}s-{end_time:.1f}s): {str(e)}")
        return None, None

def convert_mp3_to_pcm_wav(mp3_bytes):
    """Convert MP3 to PCM WAV format using ffmpeg"""
    try:
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as mp3_file:
            mp3_file.write(mp3_bytes)
            mp3_path = mp3_file.name
        
        wav_path = tempfile.mktemp(suffix='.wav')
        
        command = [
            'ffmpeg',
            '-i', mp3_path,
            '-ar', '16000',
            '-ac', '1',
            '-f', 'wav',
            '-y',
            wav_path
        ]
        
        result = subprocess.run(command, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise Exception(f"FFmpeg error: {result.stderr}")
        
        with open(wav_path, 'rb') as wav_file:
            wav_bytes = wav_file.read()
        
        os.unlink(mp3_path)
        os.unlink(wav_path)
        return wav_bytes, 16000
        
    except Exception as e:
        st.error(f"MP3 conversion error: {str(e)}")
        return None, None

def get_audio_format(filename):
    """Extract audio format from filename"""
    ext = filename.split('.')[-1].lower()
    return 'mp3' if ext in ['mp3', 'mpeg'] else ext

def get_audio_metadata(audio_bytes, audio_format):
    """Extract audio metadata (duration and sample rate)"""
    try:
        if audio_format == 'mp3':
            audio = MP3(io.BytesIO(audio_bytes))
            return audio.info.length, audio.info.sample_rate
        elif audio_format == 'wav':
            with wave.open(io.BytesIO(audio_bytes), 'rb') as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                return frames / float(rate), rate
    except Exception as e:
        st.warning(f"Could not extract metadata: {str(e)}")
        return 0, 16000

def transcribe_audio_streaming(transcribe_client, audio_bytes, sample_rate=16000, audio_format='wav'):
    """Transcribe audio using Amazon Transcribe Streaming with real-time processing callback"""
    import asyncio
    from amazon_transcribe.client import TranscribeStreamingClient
    from amazon_transcribe.handlers import TranscriptResultStreamHandler
    from amazon_transcribe.model import TranscriptEvent
    
    class TranscriptHandler(TranscriptResultStreamHandler):
        def __init__(self, transcript_result_stream, callback=None):
            super().__init__(transcript_result_stream)
            self.transcript_parts = []
            self.current_buffer = ""
            self.word_count = 0
            self.callback = callback
            
        async def handle_transcript_event(self, transcript_event: TranscriptEvent):
            results = transcript_event.transcript.results
            for result in results:
                if not result.is_partial:
                    for alt in result.alternatives:
                        transcript_text = alt.transcript
                        self.transcript_parts.append(transcript_text)
                        self.current_buffer += " " + transcript_text
                        
                        # Count words in buffer
                        words = self.current_buffer.strip().split()
                        
                        # When we have 50+ words, trigger callback for processing
                        if len(words) >= 50:
                            chunk_text = ' '.join(words[:50])
                            self.current_buffer = ' '.join(words[50:])  # Keep remaining words
                            
                            # Call the callback function to process this chunk immediately
                            if self.callback:
                                await self.callback(chunk_text)
    
    async def transcribe_stream(chunk_callback=None):
        try:
            # Create streaming client
            client = TranscribeStreamingClient(region="us-east-1")
            
            # Amazon Transcribe Streaming only supports PCM for real-time
            # Audio should already be converted to WAV/PCM format
            media_encoding = "pcm"
            
            # Start streaming transcription
            stream = await client.start_stream_transcription(
                language_code="en-US",
                media_sample_rate_hz=sample_rate,
                media_encoding=media_encoding,
            )
            
            # Create handler with the output stream and callback
            handler = TranscriptHandler(stream.output_stream, chunk_callback)
            
            # Create audio stream generator
            async def audio_generator():
                # Split audio into chunks of 8KB (optimized for streaming)
                chunk_size = 1024 * 8
                for i in range(0, len(audio_bytes), chunk_size):
                    chunk = audio_bytes[i:i + chunk_size]
                    yield chunk
                    await asyncio.sleep(0.01)  # Small delay to simulate real-time
            
            # Process audio stream
            async def send_audio():
                async for chunk in audio_generator():
                    await stream.input_stream.send_audio_event(audio_chunk=chunk)
                await stream.input_stream.end_stream()
            
            # Run both send and receive concurrently
            await asyncio.gather(
                send_audio(),
                handler.handle_events()
            )
            
            # Process any remaining text in buffer
            if handler.current_buffer.strip() and chunk_callback:
                await chunk_callback(handler.current_buffer.strip())
            
            return handler.transcript_parts
            
        except Exception as e:
            st.error(f"Transcription error: {str(e)}")
            return []
    
    return transcribe_stream

def classify_scam(bedrock_client, transcript_snippet, rolling_context=None):
    """Classify if transcript snippet is a scam using Llama 3.3 70B with rolling context from past chunks"""
    system_prompt = """You are a conservative scam-call classifier for phone call transcripts.

Your job is to decide whether a given CALL TRANSCRIPT SNIPPET is part of a scam attempt.

You must output exactly one of:
- True
- False
- Uncertain

DEFINITIONS
- "Scam" = The caller's primary goal is to DECEIVE the recipient in order to obtain money, financial information, account access, credentials, or other sensitive information.
- You should only output True when the snippet contains CLEAR evidence of deceptive intent.

STRONG INDICATORS OF A SCAM:
- Asks for sensitive data: card number, CVV, banking login, SSN, passcode, PIN, password
- Pressures immediate payment to avoid consequences (arrest, lawsuit, account closure)
- Offers unrealistic rewards then asks for payment or personal data
- Impersonates trusted entities deceptively (bank, government, tech support)
- Requests unusual payment methods: gift cards, crypto, wire transfers, prepaid cards

REASONS TO AVOID FALSE POSITIVES:
- Generic business calls (surveys, reminders, customer service, normal sales)
- Legitimate billing/collection calls with clear identification
- Calls mentioning money/bills without deception or pressure

HANDLING UNCERTAIN CASES
- If snippet is too short or missing context, output Uncertain
- If could be either scam OR legitimate, output Uncertain
- If just giving information without asking for sensitive data, output False

CLASSIFICATION RULES
- Output True only when there is clear evidence of scam behavior
- Output False when the call appears legitimate
- Output Uncertain when evidence is insufficient

IMPORTANT: Use rolling context from previous chunks (if provided) to help with classification, but base your primary judgment on the current snippet. Previous context helps establish patterns but should not override clear evidence in the current snippet.

OUTPUT FORMAT:
Classification: [True/False/Uncertain]
Reason: [One clear sentence explaining your decision]"""
    
    if rolling_context and len(rolling_context) > 0:
        context_text = "\n\nPrevious Context (from earlier chunks):\n" + "\n".join(f"- {ctx}" for ctx in rolling_context)
        user_prompt = f"{context_text}\n\nCurrent Snippet:\n{transcript_snippet}\n\nClassify this current snippet."
    else:
        user_prompt = f"Transcript Snippet:\n{transcript_snippet}"
    
    try:
        request_body = {
            "schemaVersion": "messages-v1",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"text": user_prompt}
                    ]
                }
            ],
            "system": [
                {
                    "text": system_prompt
                }
            ],
            "inferenceConfig": {
                "temperature": 0.0,
                "maxTokens": 200
            }
        }
        
        response = bedrock_client.invoke_model(
            modelId='us.meta.llama3-3-70b-instruct-v1:0',
            contentType='application/json',
            accept='application/json',
            body=json.dumps(request_body)
        )
        
        response_body = json.loads(response['body'].read())
        
        if 'output' in response_body and 'message' in response_body['output']:
            content = response_body['output']['message'].get('content', [])
            for item in content:
                if 'text' in item:
                    result_text = item['text'].strip()
                    
                    classification = "Uncertain"
                    reason = "Unable to determine"
                    
                    if "Classification:" in result_text and "Reason:" in result_text:
                        lines = result_text.split('\n')
                        for line in lines:
                            if line.startswith("Classification:"):
                                class_value = line.replace("Classification:", "").strip()
                                if class_value in ["True", "False", "Uncertain"]:
                                    classification = class_value
                            elif line.startswith("Reason:"):
                                reason = line.replace("Reason:", "").strip()
                    else:
                        result_lower = result_text.lower()
                        if "scam" in result_lower and ("detected" in result_lower or "likely" in result_lower or "true" in result_lower):
                            classification = "True"
                            reason = result_text[:200]
                        elif "safe" in result_lower or "legitimate" in result_lower or "not a scam" in result_lower:
                            classification = "False"
                            reason = result_text[:200]
                        else:
                            classification = "Uncertain"
                            reason = result_text[:200]
                    
                    return classification, reason
        
        return "Uncertain", "No response from model"
        
    except Exception as e:
        st.error(f"Error in scam classification: {str(e)}")
        return "Uncertain", f"Error: {str(e)}"

def detect_synthetic_audio_chunk(sagemaker_client, audio_float32, sample_rate):
    """Detect if audio chunk is synthetic using SageMaker endpoint"""
    endpoint_name = 'huggingface-pytorch-inference-2025-01-08-16-01-03-349'
    
    try:
        if audio_float32 is None or len(audio_float32) == 0:
            return None
        
        payload = {
            "inputs": audio_float32.tolist(),
            "parameters": {
                "sample_rate": sample_rate
            }
        }
        
        response = sagemaker_client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps(payload)
        )
        
        result = json.loads(response['Body'].read().decode())
        return result
        
    except Exception as e:
        st.error(f"Error in synthetic detection: {str(e)}")
        return None

# Main UI
st.title("🔒 Real-Time Scam Call Detector")
st.markdown("Upload an audio file to analyze it for scam indicators and synthetic voice detection")

# Initialize AWS clients
bedrock_client, sagemaker_client, dynamodb, transcribe_client = get_aws_clients()

# Check and create tables if needed
if not check_and_create_tables(dynamodb):
    st.error("Failed to initialize DynamoDB tables. Please check your AWS credentials.")
    st.stop()

# File uploader
audio_file = st.file_uploader("Choose an audio file", type=['mp3', 'wav'], key='audio_uploader')

if audio_file is not None:
    st.audio(audio_file, format=f'audio/{audio_file.name.split(".")[-1]}')
    
    audio_bytes = audio_file.read()
    original_format = get_audio_format(audio_file.name)
    
    st.info(f"**File:** {audio_file.name} | **Format:** {original_format.upper()}")
    
    audio_duration, sample_rate = get_audio_metadata(audio_bytes, original_format)
    
    if original_format == 'mp3':
        with st.spinner("Converting MP3 to WAV..."):
            audio_bytes, sample_rate = convert_mp3_to_pcm_wav(audio_bytes)
            if audio_bytes is None:
                st.error("Failed to convert MP3 to WAV")
                st.stop()
            audio_format = 'wav'
            processing_bytes = audio_bytes
    else:
        audio_format = original_format
        processing_bytes = audio_bytes
    
    st.success(f"✅ Audio loaded | Duration: {audio_duration:.2f}s | Sample Rate: {sample_rate}Hz")
    
    if store_call_session(dynamodb, st.session_state.session_id, audio_file.name, audio_duration):
        st.success(f"📊 Session created: `{st.session_state.session_id}`")
    
    st.markdown("---")
    st.subheader("🎙️ Real-Time Analysis")
    
    st.session_state.scam_results = []
    st.session_state.chart_data = {'chunks': [], 'synthetic_scores': [], 'scam_scores': []}
    
    progress_placeholder = st.empty()
    transcription_container = st.container()
    
    col_chart, col_donut = st.columns([2, 1])
    with col_chart:
        chart_placeholder = st.empty()
    with col_donut:
        donut_placeholder = st.empty()
    
    chunk_number = 0
    rolling_context = []
    
    async def process_chunk_realtime(chunk_text):
        """Process each chunk as it arrives from Amazon Transcribe"""
        nonlocal chunk_number, rolling_context
        
        chunk_number += 1
        progress_placeholder.info(f"🔄 Processing chunk {chunk_number}... Time: {datetime.now().strftime('%H:%M:%S')}s")
        
        # Calculate approximate timestamp based on chunk number
        # Assuming ~50 words per chunk and average speaking rate of ~150 words/min = ~20 seconds per chunk
        estimated_duration = chunk_number * 20
        mins = int(estimated_duration // 60)
        secs = int(estimated_duration % 60)
        timestamp = f"{mins:02d}:{secs:02d}"
        
        # Estimate start and end times
        start_time = (chunk_number - 1) * 20
        end_time = min(start_time + 20, audio_duration)
        chunk_duration = end_time - start_time
        
        # Extract audio chunk for this transcript segment
        audio_float32, audio_chunk_bytes = extract_audio_chunk(audio_bytes, start_time, end_time, sample_rate, original_format)
        
        # PARALLEL PROCESSING: Run scam classification and synthetic detection concurrently
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        
        executor = ThreadPoolExecutor(max_workers=2)
        loop = asyncio.get_event_loop()
        
        classification_future = loop.run_in_executor(
            executor, 
            classify_scam, 
            bedrock_client, 
            chunk_text,
            rolling_context
        )
        
        if audio_float32 is not None:
            synthetic_future = loop.run_in_executor(
                executor,
                detect_synthetic_audio_chunk,
                sagemaker_client,
                audio_float32,
                sample_rate
            )
        else:
            synthetic_future = None
        
        classification, reason = await classification_future
        synthetic_result = await synthetic_future if synthetic_future else None
        
        # Update rolling context (keep last 3 chunks)
        if "silence" not in chunk_text.lower():
            rolling_context.append(chunk_text)
            if len(rolling_context) > 3:
                rolling_context.pop(0)
        
        # Store results
        st.session_state.scam_results.append({
            'chunk_id': chunk_number,
            'classification': classification,
            'reason': reason,
            'synthetic_result': synthetic_result
        })
        
        # Store in DynamoDB
        store_scam_classification(
            dynamodb,
            st.session_state.session_id,
            chunk_number,
            classification,
            reason,
            chunk_text,
            timestamp
        )
        
        if synthetic_result:
            store_synthetic_result(
                dynamodb,
                st.session_state.session_id,
                chunk_number,
                synthetic_result,
                audio_file.name,
                chunk_duration
            )
        
        # Update chart data
        scam_score = 1.0 if classification == "True" else (0.5 if classification == "Uncertain" else 0.0)
        st.session_state.chart_data['chunks'].append(chunk_number)
        st.session_state.chart_data['scam_scores'].append(scam_score)
        
        synthetic_score = 0.0
        if synthetic_result:
            predictions = synthetic_result.get('predictions', [])
            if predictions:
                pair_probs = predictions[0].get('pair_probabilities', [])
                if pair_probs:
                    synthetic_score = pair_probs[0].get('Synthetic', 0.0)
        st.session_state.chart_data['synthetic_scores'].append(synthetic_score)
        
        # Update real-time line chart
        if len(st.session_state.chart_data['chunks']) > 0:
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=st.session_state.chart_data['chunks'],
                y=st.session_state.chart_data['scam_scores'],
                mode='lines+markers',
                name='Scam Score',
                line=dict(color='#ff4b4b', width=3),
                marker=dict(size=8, symbol='circle'),
                hovertemplate='<b>Chunk %{x}</b><br>Scam Score: %{y:.0%}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=st.session_state.chart_data['chunks'],
                y=st.session_state.chart_data['synthetic_scores'],
                mode='lines+markers',
                name='Synthetic Score',
                line=dict(color='#ffc400', width=3),
                marker=dict(size=8, symbol='square'),
                hovertemplate='<b>Chunk %{x}</b><br>Synthetic Score: %{y:.0%}<extra></extra>'
            ))
            
            fig.update_layout(
                title=dict(
                    text="<b>Real-Time Detection Scores</b>",
                    x=0.5,
                    xanchor='center',
                    font=dict(size=16, color='#e0e0e0')
                ),
                xaxis=dict(
                    title="<b>Chunk Number</b>",
                    dtick=1,
                    color='#b0b0b0',
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='#2a2a2a',
                    zeroline=False,
                    title_font=dict(size=14, color='#00d9ff')
                ),
                yaxis=dict(
                    title="<b>Detection Score</b>",
                    range=[0, 1.05],
                    tickformat='.0%',
                    color='#b0b0b0',
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='#2a2a2a',
                    zeroline=True,
                    zerolinecolor='#404040',
                    zerolinewidth=2,
                    title_font=dict(size=14, color='#00d9ff')
                ),
                hovermode='x unified',
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color='#e0e0e0', size=12),
                    bgcolor='rgba(42, 42, 42, 0.8)',
                    bordercolor='#404040',
                    borderwidth=1
                ),
                height=450,
                margin=dict(t=100, b=60, l=70, r=30),
                plot_bgcolor='#0d0d0d',
                paper_bgcolor='#1a1a1a',
                font=dict(color='#b0b0b0', family='Arial')
            )
            
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"history_chart_{chunk_number}")
            
            # Update real-time donut chart for DeepFake analysis
            synthetic_count = 0
            total_chunks_with_audio = 0
            for r in st.session_state.scam_results:
                if r.get('synthetic_result'):
                    total_chunks_with_audio += 1
                    predictions = r['synthetic_result'].get('predictions', [])
                    if predictions and predictions[0].get('final_classification') == 'SYNTHETIC':
                        synthetic_count += 1
            
            if total_chunks_with_audio > 0:
                non_synthetic_count = total_chunks_with_audio - synthetic_count
                synthetic_percentage = (synthetic_count / total_chunks_with_audio) * 100
                
                donut_fig = go.Figure(data=[go.Pie(
                    labels=['Synthetic', 'Non-Synthetic'],
                    values=[synthetic_count, non_synthetic_count],
                    hole=0.6,
                    marker=dict(colors=['#ff4b4b', '#00cc88']),
                    textinfo='label+percent',
                    textfont=dict(size=12, color='#e0e0e0'),
                    hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
                )])
                
                donut_fig.update_layout(
                    title=dict(
                        text="<b>DeepFake</b>",
                        x=0.5,
                        xanchor='center',
                        font=dict(size=14, color='#e0e0e0')
                    ),
                    annotations=[dict(
                        text=f'<b>{synthetic_percentage:.1f}%</b>',
                        x=0.5, y=0.5,
                        font=dict(size=16, color='#e0e0e0'),
                        showarrow=False
                    )],
                    showlegend=False,
                    height=450,
                    margin=dict(t=60, b=20, l=20, r=20),
                    plot_bgcolor='#1a1a1a',
                    paper_bgcolor='#1a1a1a'
                )
                
                donut_placeholder.plotly_chart(donut_fig, use_container_width=True, key=f"realtime_donut_{chunk_number}")
        
        # Display results
        with transcription_container:
            with st.expander(f"📄 Chunk {chunk_number} - {classification}", expanded=True):
                st.write(f"**Time:** {datetime.now().strftime('%H:%M:%S')}s | **Audio Duration:** {timestamp}")
                
                display_text = ""
                if rolling_context and len(rolling_context) > 0:
                    for i, context_text in enumerate(rolling_context):
                        if "silence" not in context_text:
                            display_text += f" {context_text}"
                display_text += f" {chunk_text}"
               
                st.write(f"**Text:** {display_text}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**🔍 Scam Detection:**")
                    if classification == "True":
                        st.error("🚨 **SCAM DETECTED**")
                        st.write(f"**{reason}**")
                    elif classification == "False":
                        st.success("✅ **SAFE**")
                        st.write(f"**{reason}**")
                    else:
                        st.warning("⚠️ **UNCERTAIN**")
                        st.write(f"**{reason}**")
                
                with col2:
                    st.write("**🔬 DeepFake Detection:**")
                    if synthetic_result:
                        predictions = synthetic_result.get('predictions', [])
                        if predictions:
                            pred = predictions[0]
                            final_class = pred.get('final_classification', 'Unknown')
                            if final_class == "SYNTHETIC":
                                st.error("🤖 **SYNTHETIC**")
                            else:
                                st.success("👤 **NON-SYNTHETIC**")
                            
                            pair_probs = pred.get('pair_probabilities', [])
                            if pair_probs:
                                prob_dict = pair_probs[0]
                                st.write(f"Synthetic: {prob_dict.get('Synthetic', 0):.2%}")
                                st.write(f"Non-Synthetic: {prob_dict.get('Non-Synthetic', 0):.2%}")
                            
                            if audio_chunk_bytes is not None:
                                st.audio(audio_chunk_bytes, format='audio/wav')
                        else:
                            st.warning("⚠️ No predictions available")
                    elif audio_float32 is None:
                        st.warning("⚠️ Audio chunk extraction failed")
                    else:
                        st.error("❌ Detection failed")
                
                st.caption("💾 Stored in DynamoDB")
    
    # Start real-time transcription with callback
    with st.spinner("🎙️ Transcribing and analyzing audio in real-time..."):
        import asyncio
        
        transcribe_stream_fn = transcribe_audio_streaming(transcribe_client, processing_bytes, sample_rate, audio_format)
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            transcript_parts = loop.run_until_complete(transcribe_stream_fn(chunk_callback=process_chunk_realtime))
            loop.close()
            
            if not transcript_parts:
                st.error("Failed to transcribe audio")
            else:
                progress_placeholder.success(f"✅ All chunks processed! Time: {datetime.now().strftime('%H:%M:%S')}s")
                
        except Exception as e:
            loop.close()
            st.error(f"Processing error: {str(e)}")
    
    st.markdown("---")
    st.subheader("📊 Analysis Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    scam_count = sum(1 for r in st.session_state.scam_results if r['classification'] == 'True')
    safe_count = sum(1 for r in st.session_state.scam_results if r['classification'] == 'False')
    uncertain_count = sum(1 for r in st.session_state.scam_results if r['classification'] == 'Uncertain')
    
    synthetic_count = 0
    total_chunks_with_audio = 0
    for r in st.session_state.scam_results:
        if r.get('synthetic_result'):
            total_chunks_with_audio += 1
            predictions = r['synthetic_result'].get('predictions', [])
            if predictions and predictions[0].get('final_classification') == 'SYNTHETIC':
                synthetic_count += 1
    
    with col1:
        st.metric("Total Chunks", len(st.session_state.scam_results))
    with col2:
        st.metric("🚨 Scam Detected", scam_count)
    with col3:
        st.metric("✅ Safe", safe_count)
    with col4:
        st.metric("🤖 Uncertain", uncertain_count)
    
    st.markdown("---")
    st.subheader("🔬 Overall DeepFake Audio Analysis")
    
    if total_chunks_with_audio > 0:
        non_synthetic_count = total_chunks_with_audio - synthetic_count
        synthetic_percentage = (synthetic_count / total_chunks_with_audio) * 100
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("🤖 DeepFake Chunks", synthetic_count)
        with col_b:
            st.metric("👤 Non-DeepFake Chunks", non_synthetic_count)
        with col_c:
            st.metric("📊 DeepFake Percentage", f"{synthetic_percentage:.1f}%")
    else:
        st.info("No deepfake audio detection results available for this session.")
    
    summary = {
        'total_chunks': len(st.session_state.scam_results),
        'scam_count': scam_count,
        'safe_count': safe_count,
        'uncertain_count': uncertain_count
    }
    update_call_session_status(dynamodb, st.session_state.session_id, 'completed', summary)
    
    st.success("✅ Analysis complete! All results stored in DynamoDB")
    st.info(f"📊 View results using Session ID: `{st.session_state.session_id}`")


else:
    st.info("👆 Please upload an audio file to begin analysis")
