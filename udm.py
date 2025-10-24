# udm_openrouter.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import json
import uuid
import logging
import aiofiles
import os
from typing import Dict, List, Any, Optional
from enum import Enum
import httpx
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Universal Data Migrator",
    description="AI-powered data migration for chat platforms and equity management SaaS using OpenRouter",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== CONFIGURATION ====================
class Config:
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "your-openrouter-key-here")
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    SUPPORTED_MODELS = [
        "google/gemini-pro:free",  # Free option
        "anthropic/claude-3-sonnet",  # Good balance
        "meta-llama/llama-3-70b-instruct",  # Open source
        "openai/gpt-3.5-turbo"  # Cost-effective
    ]
    DEFAULT_MODEL = "google/gemini-pro:free"

config = Config()

# ==================== DATA MODELS ====================
class MigrationType(str, Enum):
    CHAT_PLATFORM = "chat_platform"
    EQUITY_SAAS = "equity_saas"
    CUSTOM = "custom"

class ChatPlatform(str, Enum):
    WHATSAPP = "whatsapp"
    TELEGRAM = "telegram"
    SLACK = "slack"
    DISCORD = "discord"
    IMO = "imo"
    SIGNAL = "signal"
    CUSTOM = "custom"

class EquityPlatform(str, Enum):
    CARTA = "carta"
    ANGEL_LIST = "angel_list"
    GUST = "gust"
    CAPSHARE = "capshare"
    EQUITYEDGE = "equityedge"
    CUSTOM = "custom"

class MigrationRequest(BaseModel):
    migration_type: MigrationType
    source_platform: str
    target_platform: str
    source_format: str
    target_format: str
    auto_map_fields: bool = True
    custom_mapping: Optional[Dict[str, str]] = None
    ai_model: str = config.DEFAULT_MODEL

class MigrationResponse(BaseModel):
    job_id: str
    status: str
    message: str
    processed_records: int
    download_url: Optional[str] = None
    mapping_summary: Optional[Dict[str, Any]] = None
    ai_model_used: Optional[str] = None

# ==================== OPENROUTER CLIENT ====================
class OpenRouterClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = config.OPENROUTER_BASE_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://udm-app.com",  # Required by OpenRouter
            "X-Title": "Universal Data Migrator"
        }

    async def get_models(self):
        """Get available models from OpenRouter"""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{self.base_url}/models", headers=self.headers)
                return response.json()
        except Exception as e:
            logger.error(f"Error fetching models: {e}")
            return {"error": str(e)}

    async def chat_completion(self, messages: List[Dict], model: str = None, temperature: float = 0.1):
        """Send chat completion request to OpenRouter"""
        if not model:
            model = config.DEFAULT_MODEL

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4000
        }

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers,
                    json=payload,
                    timeout=30.0
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result["choices"][0]["message"]["content"]
                else:
                    error_msg = f"OpenRouter API error: {response.status_code} - {response.text}"
                    logger.error(error_msg)
                    raise Exception(error_msg)
                    
        except Exception as e:
            logger.error(f"OpenRouter request failed: {e}")
            raise

# Initialize OpenRouter client
openrouter_client = OpenRouterClient(config.OPENROUTER_API_KEY)

# ==================== AI MAPPING SERVICE ====================
class AIMapper:
    def __init__(self, openrouter_client):
        self.client = openrouter_client
    
    async def suggest_field_mapping(self, source_sample: Dict, target_format: str, context: str = None, model: str = None):
        """Use OpenRouter to suggest field mappings between formats"""
        
        try:
            prompt = self._build_mapping_prompt(source_sample, target_format, context)
            
            messages = [
                {
                    "role": "system", 
                    "content": """You are a data migration expert. Analyze source data and suggest field mappings to target format.
                    Return ONLY a JSON object with this structure: {"mappings": {"source_field1": "target_field1", ...}}
                    Do not include any explanations or other text."""
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ]
            
            response = await self.client.chat_completion(messages, model=model)
            
            # Try to parse JSON response
            try:
                import re
                # Extract JSON from response if there's any extra text
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    response = json_match.group()
                
                mapping_data = json.loads(response)
                return mapping_data.get("mappings", {})
                
            except json.JSONDecodeError:
                # If JSON parsing fails, use rule-based fallback
                logger.warning("AI response not valid JSON, using rule-based mapping")
                return self._rule_based_mapping(source_sample, target_format)
            
        except Exception as e:
            logger.warning(f"AI mapping failed, using rule-based: {str(e)}")
            return self._rule_based_mapping(source_sample, target_format)
    
    def _build_mapping_prompt(self, source_sample, target_format, context):
        """Build prompt for AI field mapping"""
        sample_str = json.dumps(source_sample, indent=2) if source_sample else "No sample data"
        
        return f"""
        CONTEXT: {context or 'General data migration'}
        
        SOURCE DATA SAMPLE:
        {sample_str}
        
        TARGET FORMAT: {target_format}
        
        Analyze the source data fields and map them to appropriate field names in the target format.
        Consider the context and data semantics.
        
        Return ONLY a JSON object with field mappings in this exact format:
        {{"mappings": {{"source_field1": "target_field1", "source_field2": "target_field2"}}}}
        """
    
    def _rule_based_mapping(self, source_sample, target_format):
        """Fallback rule-based mapping"""
        common_mappings = {
            'chat': {
                'timestamp': 'timestamp',
                'date': 'date',
                'time': 'time',
                'sender': 'author',
                'user': 'user_id',
                'message': 'content',
                'text': 'content',
                'from': 'author',
                'to': 'recipient'
            },
            'equity': {
                'name': 'investor_name',
                'shareholder': 'investor_name',
                'stockholder': 'investor_name',
                'shares': 'shares_issued',
                'quantity': 'shares_issued',
                'amount': 'shares_issued',
                'type': 'security_type',
                'class': 'security_type',
                'security': 'security_type',
                'date': 'issue_date',
                'grant': 'grant_date',
                'email': 'email_address'
            }
        }
        
        # Choose mapping set based on context
        if 'chat' in target_format.lower() or any(field in str(source_sample).lower() for field in ['message', 'sender', 'text', 'chat']):
            mapping_set = common_mappings['chat']
        else:
            mapping_set = common_mappings['equity']
        
        # Map available fields
        mapping = {}
        if source_sample:
            for source_field in source_sample.keys():
                source_lower = source_field.lower()
                mapped = False
                for common_field, target_field in mapping_set.items():
                    if common_field in source_lower:
                        mapping[source_field] = target_field
                        mapped = True
                        break
                if not mapped:
                    # No match found, use original field name
                    mapping[source_field] = source_field
        
        return mapping
    
    async def analyze_data_structure(self, content: str, file_type: str, model: str = None):
        """Use AI to analyze and understand data structure"""
        try:
            prompt = f"""
            Analyze this {file_type} data and describe its structure:
            
            DATA SAMPLE:
            {content[:2000]}  # Limit content length
            
            Provide a JSON response with:
            - data_type (chat, equity, financial, etc.)
            - detected_platform (if any)
            - key_fields (list of important fields)
            - suggested_transformations
            """
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a data structure analyst. Analyze data samples and identify their structure and type."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            response = await self.client.chat_completion(messages, model=model)
            return response
            
        except Exception as e:
            logger.error(f"Data analysis failed: {e}")
            return {"error": str(e)}

# Initialize AI Mapper
ai_mapper = AIMapper(openrouter_client)

# ==================== MIGRATION SERVICES ====================
class ChatMigrator:
    def __init__(self, ai_mapper):
        self.supported_platforms = {
            'whatsapp': self._parse_whatsapp,
            'telegram': self._parse_telegram,
            'slack': self._parse_slack,
            'discord': self._parse_discord,
            'custom': self._parse_custom
        }
        self.ai_mapper = ai_mapper
    
    async def process(self, content, source_format, source_platform, target_platform, target_format, auto_map=True, ai_model=None):
        try:
            # Parse source data
            parser = self.supported_platforms.get(source_platform.lower(), self._parse_custom)
            source_data = await parser(content, source_format)
            
            if not source_data:
                return {"error": "No data could be parsed from the file"}
            
            # AI-powered field mapping if auto_map enabled
            if auto_map:
                sample = source_data[0] if source_data else {}
                mapping = await self.ai_mapper.suggest_field_mapping(
                    source_sample=sample,
                    target_format=target_platform,
                    context=f"chat migration from {source_platform} to {target_platform}",
                    model=ai_model
                )
            else:
                mapping = self._get_default_mapping(source_platform, target_platform)
            
            # Transform data
            transformed_data = self._transform_data(source_data, mapping, target_platform)
            
            # Export to target format
            result = self._export_data(transformed_data, target_format)
            
            return {
                "processed_records": len(transformed_data),
                "data": result,
                "mapping_summary": mapping,
                "download_url": f"/download/{uuid.uuid4()}",
                "ai_model_used": ai_model
            }
            
        except Exception as e:
            logger.error(f"Chat migration error: {str(e)}")
            return {"error": str(e)}
    
    async def _parse_whatsapp(self, content, format):
        """Parse WhatsApp chat exports"""
        try:
            if format == 'txt':
                text_content = content.decode('utf-8', errors='ignore')
                lines = text_content.split('\n')
                messages = []
                current_message = {}
                
                for line in lines:
                    line = line.strip()
                    if line:
                        # WhatsApp format: [Date, Time] Sender: Message
                        if line.startswith('['):
                            if current_message:
                                messages.append(current_message)
                            parts = line.split('] ', 1)
                            if len(parts) == 2:
                                timestamp = parts[0][1:]  # Remove opening bracket
                                rest = parts[1].split(': ', 1)
                                if len(rest) == 2:
                                    current_message = {
                                        'timestamp': timestamp,
                                        'sender': rest[0],
                                        'message': rest[1],
                                        'platform': 'whatsapp'
                                    }
                if current_message:
                    messages.append(current_message)
                return messages
            return []
        except Exception as e:
            logger.error(f"WhatsApp parsing error: {e}")
            return []
    
    async def _parse_telegram(self, content, format):
        """Parse Telegram JSON exports"""
        try:
            if format == 'json':
                data = json.loads(content)
                return data.get('messages', [])
            return []
        except Exception as e:
            logger.error(f"Telegram parsing error: {e}")
            return []
    
    async def _parse_slack(self, content, format):
        """Parse Slack exports"""
        try:
            if format == 'json':
                data = json.loads(content)
                messages = []
                for msg in data:
                    if isinstance(msg, dict):
                        messages.append({
                            'timestamp': msg.get('ts'),
                            'user': msg.get('user'),
                            'text': msg.get('text'),
                            'channel': msg.get('channel'),
                            'platform': 'slack'
                        })
                return messages
            return []
        except Exception as e:
            logger.error(f"Slack parsing error: {e}")
            return []
    
    async def _parse_discord(self, content, format):
        """Parse Discord exports"""
        try:
            if format == 'csv':
                df = pd.read_csv(pd.compat.StringIO(content.decode('utf-8')))
                return df.to_dict('records')
            elif format == 'json':
                data = json.loads(content)
                return data
            return []
        except Exception as e:
            logger.error(f"Discord parsing error: {e}")
            return []
    
    async def _parse_custom(self, content, format):
        """Parse custom format"""
        try:
            # Try common formats
            if format == 'csv':
                df = pd.read_csv(pd.compat.StringIO(content.decode('utf-8')))
                return df.to_dict('records')
            elif format == 'json':
                return json.loads(content)
            else:
                # Return as text lines
                text_content = content.decode('utf-8', errors='ignore')
                return [{"line": line, "raw_content": line} for line in text_content.split('\n') if line.strip()]
        except Exception as e:
            logger.error(f"Custom parsing error: {e}")
            return []
    
    def _get_default_mapping(self, source_platform, target_platform):
        """Get default field mappings between platforms"""
        base_mappings = {
            'timestamp': 'timestamp',
            'sender': 'author',
            'message': 'content',
            'user': 'user_id',
            'text': 'content'
        }
        return base_mappings
    
    def _transform_data(self, source_data, mapping, target_platform):
        """Transform data using field mapping"""
        transformed = []
        for item in source_data:
            if isinstance(item, dict):
                new_item = {}
                for source_field, target_field in mapping.items():
                    if source_field in item:
                        new_item[target_field] = item[source_field]
                new_item['platform'] = target_platform
                transformed.append(new_item)
        return transformed
    
    def _export_data(self, data, target_format):
        """Export data to target format"""
        try:
            if not data:
                return "No data to export"
                
            if target_format == 'json':
                return json.dumps(data, indent=2, ensure_ascii=False)
            elif target_format == 'csv':
                df = pd.DataFrame(data)
                return df.to_csv(index=False)
            elif target_format == 'xlsx':
                df = pd.DataFrame(data)
                output = pd.ExcelWriter("temp.xlsx", engine='openpyxl')
                df.to_excel(output, index=False)
                output.close()
                with open("temp.xlsx", "rb") as f:
                    return f.read()
            else:
                return str(data)
        except Exception as e:
            logger.error(f"Export error: {e}")
            return f"Export failed: {str(e)}"

class EquityMigrator:
    def __init__(self, ai_mapper):
        self.equity_fields = [
            'shareholder_name', 'shareholder_email', 'shares_issued',
            'share_type', 'issue_date', 'vesting_schedule', 'strike_price',
            'exercise_price', 'grant_date', 'expiration_date'
        ]
        self.ai_mapper = ai_mapper
    
    async def process(self, content, source_format, source_platform, target_platform, target_format, auto_map=True, ai_model=None):
        try:
            # Parse equity data based on source platform
            source_data = await self._parse_equity_data(content, source_format, source_platform)
            
            if not source_data:
                return {"error": "No equity data could be parsed from the file"}
            
            # AI-powered mapping for equity-specific fields
            if auto_map:
                sample = source_data[0] if source_data else {}
                mapping = await self.ai_mapper.suggest_field_mapping(
                    source_sample=sample,
                    target_format=target_platform,
                    context=f"equity data migration from {source_platform} to {target_platform}",
                    model=ai_model
                )
            else:
                mapping = self._get_equity_mapping(source_platform, target_platform)
            
            # Transform equity data
            transformed_data = self._transform_equity_data(source_data, mapping)
            
            # Validate equity data
            validated_data = self._validate_equity_data(transformed_data)
            
            # Export
            result = self._export_equity_data(validated_data, target_format)
            
            return {
                "processed_records": len(validated_data),
                "data": result,
                "mapping_summary": mapping,
                "validation_errors": len(transformed_data) - len(validated_data),
                "ai_model_used": ai_model
            }
            
        except Exception as e:
            logger.error(f"Equity migration error: {str(e)}")
            return {"error": str(e)}
    
    async def _parse_equity_data(self, content, format, platform):
        """Parse equity data from various platforms"""
        try:
            if format == 'csv':
                df = pd.read_csv(pd.compat.StringIO(content.decode('utf-8')))
                data = df.to_dict('records')
                
                # Platform-specific cleaning
                if platform == 'carta':
                    return self._clean_carta_data(data)
                elif platform == 'angel_list':
                    return self._clean_angellist_data(data)
                elif platform == 'gust':
                    return self._clean_gust_data(data)
                else:
                    return data
                    
            elif format == 'json':
                data = json.loads(content)
                return data
            elif format == 'xlsx':
                df = pd.read_excel(content)
                return df.to_dict('records')
            else:
                return []
        except Exception as e:
            logger.error(f"Equity parsing error: {e}")
            return []
    
    def _clean_carta_data(self, data):
        """Clean Carta-specific data format"""
        cleaned = []
        for item in data:
            if isinstance(item, dict):
                cleaned_item = {
                    'shareholder_name': item.get('Stockholder Name', item.get('stockholder_name', '')),
                    'shares_issued': item.get('Shares', item.get('shares', 0)),
                    'share_type': item.get('Security Class', item.get('security_class', 'Common')),
                    'issue_date': item.get('Issue Date', item.get('issue_date', '')),
                    'email': item.get('Email', item.get('email', ''))
                }
                cleaned.append(cleaned_item)
        return cleaned
    
    def _clean_angellist_data(self, data):
        """Clean AngelList-specific data format"""
        cleaned = []
        for item in data:
            if isinstance(item, dict):
                cleaned_item = {
                    'shareholder_name': item.get('investor_name', item.get('Investor Name', '')),
                    'shares_issued': item.get('shares', item.get('Shares', 0)),
                    'share_type': item.get('security_type', item.get('Security Type', 'Common')),
                    'issue_date': item.get('date_issued', item.get('Date Issued', '')),
                    'email': item.get('email', item.get('Email', ''))
                }
                cleaned.append(cleaned_item)
        return cleaned
    
    def _clean_gust_data(self, data):
        """Clean Gust-specific data format"""
        cleaned = []
        for item in data:
            if isinstance(item, dict):
                cleaned_item = {
                    'shareholder_name': item.get('name', item.get('Name', '')),
                    'shares_issued': item.get('number_of_shares', item.get('shares', 0)),
                    'share_type': item.get('class', item.get('Class', 'Common')),
                    'issue_date': item.get('grant_date', item.get('Grant Date', '')),
                    'email': item.get('email_address', item.get('email', ''))
                }
                cleaned.append(cleaned_item)
        return cleaned
    
    def _get_equity_mapping(self, source_platform, target_platform):
        """Get equity-specific field mappings"""
        base_equity_mapping = {
            'shareholder_name': 'investor_name',
            'shares_issued': 'shares',
            'share_type': 'security_type',
            'issue_date': 'grant_date',
            'email': 'email_address'
        }
        return base_equity_mapping
    
    def _transform_equity_data(self, source_data, mapping):
        """Transform equity data with validation"""
        transformed = []
        for item in source_data:
            if isinstance(item, dict):
                new_item = {}
                for source_field, target_field in mapping.items():
                    if source_field in item:
                        # Clean and transform values
                        value = item[source_field]
                        if 'date' in source_field:
                            value = self._normalize_date(value)
                        elif 'shares' in source_field:
                            value = self._normalize_shares(value)
                        new_item[target_field] = value
                transformed.append(new_item)
        return transformed
    
    def _validate_equity_data(self, data):
        """Validate equity data for required fields"""
        validated = []
        required_fields = ['investor_name', 'shares']
        
        for item in data:
            if isinstance(item, dict) and all(field in item and item[field] for field in required_fields):
                validated.append(item)
            else:
                logger.warning(f"Skipping invalid equity record: {item}")
        
        return validated
    
    def _normalize_date(self, date_str):
        """Normalize date formats"""
        # Basic date normalization - in production, use dateutil parser
        if isinstance(date_str, str):
            return date_str.split(' ')[0]  # Take only date part if datetime
        return date_str
    
    def _normalize_shares(self, shares):
        """Normalize share quantities"""
        try:
            if isinstance(shares, str):
                shares = shares.replace(',', '').strip()
            return float(shares)
        except:
            return 0.0
    
    def _export_equity_data(self, data, target_format):
        """Export equity data"""
        try:
            if not data:
                return "No data to export"
                
            if target_format == 'json':
                return json.dumps(data, indent=2, ensure_ascii=False)
            elif target_format == 'csv':
                df = pd.DataFrame(data)
                return df.to_csv(index=False)
            elif target_format == 'xlsx':
                df = pd.DataFrame(data)
                output = pd.ExcelWriter("temp_equity.xlsx", engine='openpyxl')
                df.to_excel(output, index=False)
                output.close()
                with open("temp_equity.xlsx", "rb") as f:
                    return f.read()
            else:
                return str(data)
        except Exception as e:
            logger.error(f"Equity export error: {e}")
            return f"Export failed: {str(e)}"

# Initialize migrators
chat_migrator = ChatMigrator(ai_mapper)
equity_migrator = EquityMigrator(ai_mapper)

# ==================== STORAGE FOR BACKGROUND JOBS ====================
migration_jobs = {}

# ==================== API ROUTES ====================
@app.get("/")
async def root():
    return {
        "message": "Universal Data Migrator API",
        "version": "2.0.0",
        "ai_provider": "OpenRouter",
        "features": [
            "Chat platform migration",
            "Equity management data transfer", 
            "AI-powered field mapping with OpenRouter",
            "Multiple format support (CSV, JSON, XLSX, TXT)"
        ]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Universal Data Migrator",
        "version": "2.0.0",
        "ai_available": bool(config.OPENROUTER_API_KEY and config.OPENROUTER_API_KEY != "your-openrouter-key-here")
    }

@app.get("/supported-platforms")
async def supported_platforms():
    return {
        "chat_platforms": [platform.value for platform in ChatPlatform],
        "equity_platforms": [platform.value for platform in EquityPlatform],
        "formats": ["csv", "json", "xlsx", "txt", "pdf"],
        "ai_models": config.SUPPORTED_MODELS
    }

@app.get("/ai-models")
async def get_ai_models():
    """Get available models from OpenRouter"""
    try:
        models = await openrouter_client.get_models()
        return {"models": models}
    except Exception as e:
        return {"error": f"Failed to fetch models: {str(e)}", "default_models": config.SUPPORTED_MODELS}

@app.post("/migrate/upload", response_model=MigrationResponse)
async def upload_and_migrate(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    migration_type: str = Form(...),
    source_platform: str = Form(...),
    target_platform: str = Form(...),
    target_format: str = Form("json"),
    auto_map: bool = Form(True),
    ai_model: str = Form(config.DEFAULT_MODEL)
):
    try:
        job_id = str(uuid.uuid4())
        
        # Validate file type
        allowed_extensions = ['csv', 'json', 'xlsx', 'txt', 'pdf']
        file_extension = file.filename.split('.')[-1].lower() if '.' in file.filename else 'txt'
        if file_extension not in allowed_extensions:
            raise HTTPException(400, f"Unsupported file type: {file_extension}. Supported: {allowed_extensions}")
        
        # Read file content
        content = await file.read()
        
        # Validate AI model
        if ai_model not in config.SUPPORTED_MODELS:
            ai_model = config.DEFAULT_MODEL
        
        # Create migration job
        migration_jobs[job_id] = {
            "status": "processing",
            "message": "Migration started",
            "processed_records": 0,
            "ai_model": ai_model
        }
        
        # Choose migrator based on type
        if migration_type == "chat_platform":
            migrator = chat_migrator
        elif migration_type == "equity_saas":
            migrator = equity_migrator
        else:
            raise HTTPException(400, "Invalid migration type. Use 'chat_platform' or 'equity_saas'")
        
        # Start background processing
        background_tasks.add_task(
            process_migration_background,
            job_id,
            migrator,
            content,
            file_extension,
            source_platform,
            target_platform,
            target_format,
            auto_map,
            ai_model
        )
        
        return MigrationResponse(
            job_id=job_id,
            status="processing",
            message="Migration started in background",
            processed_records=0,
            ai_model_used=ai_model
        )
        
    except Exception as e:
        logger.error(f"Migration initialization error: {str(e)}")
        raise HTTPException(500, f"Migration failed: {str(e)}")

@app.get("/migration-status/{job_id}")
async def get_migration_status(job_id: str):
    job = migration_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Migration job not found")
    return job

@app.post("/ai-analyze")
async def ai_analyze_data(
    file: UploadFile = File(...),
    ai_model: str = Form(config.DEFAULT_MODEL)
):
    """Use AI to analyze data structure"""
    try:
        content = await file.read()
        file_type = file.filename.split('.')[-1] if '.' in file.filename else 'text'
        
        # For text files, decode content
        if file_type in ['txt', 'csv', 'json']:
            content_str = content.decode('utf-8', errors='ignore')
        else:
            content_str = f"Binary file of type {file_type}, size: {len(content)} bytes"
        
        analysis = await ai_mapper.analyze_data_structure(content_str, file_type, ai_model)
        
        return {
            "filename": file.filename,
            "file_type": file_type,
            "analysis": analysis,
            "ai_model": ai_model
        }
        
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {str(e)}")

@app.post("/ai-suggest-mapping")
async def ai_suggest_mapping(
    source_sample: dict,
    target_format: str,
    context: str = None,
    ai_model: str = config.DEFAULT_MODEL
):
    """Get AI suggestions for field mapping"""
    try:
        mapping = await ai_mapper.suggest_field_mapping(
            source_sample, 
            target_format, 
            context,
            ai_model
        )
        return {
            "suggested_mapping": mapping,
            "ai_model": ai_model,
            "source_sample_keys": list(source_sample.keys()) if source_sample else []
        }
    except Exception as e:
        raise HTTPException(500, f"AI mapping failed: {str(e)}")

# ==================== BACKGROUND TASK ====================
async def process_migration_background(
    job_id: str,
    migrator,
    content: bytes,
    source_format: str,
    source_platform: str,
    target_platform: str,
    target_format: str,
    auto_map: bool,
    ai_model: str
):
    """Background task to process migration"""
    try:
        # Process the migration
        result = await migrator.process(
            content=content,
            source_format=source_format,
            source_platform=source_platform,
            target_platform=target_platform,
            target_format=target_format,
            auto_map=auto_map,
            ai_model=ai_model
        )
        
        if "error" in result:
            migration_jobs[job_id] = {
                "status": "failed",
                "message": f"Migration failed: {result['error']}",
                "processed_records": 0,
                "ai_model": ai_model
            }
        else:
            # Update job status
            migration_jobs[job_id] = {
                "status": "completed",
                "message": "Migration successful",
                "processed_records": result["processed_records"],
                "download_url": result.get("download_url"),
                "mapping_summary": result.get("mapping_summary"),
                "ai_model": result.get("ai_model_used", ai_model),
                "data_preview": result.get("data", "")[:500] + "..." if result.get("data") else None
            }
        
    except Exception as e:
        logger.error(f"Background processing error: {str(e)}")
        migration_jobs[job_id] = {
            "status": "failed",
            "message": f"Migration failed: {str(e)}",
            "processed_records": 0,
            "ai_model": ai_model
        }

# ==================== MAIN APPLICATION ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)