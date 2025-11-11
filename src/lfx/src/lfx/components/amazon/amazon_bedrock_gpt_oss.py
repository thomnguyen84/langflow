from langflow.field_typing import LanguageModel
from langflow.inputs.inputs import BoolInput, FloatInput, IntInput, MessageTextInput, SecretStrInput
from langflow.io import DictInput, DropdownInput

from lfx.base.models.aws_constants import AWS_REGIONS
from lfx.base.models.model import LCModelComponent


class AmazonBedrockGPTOSSComponent(LCModelComponent):
    display_name: str = "Amazon Bedrock GPT-OSS"
    description: str = (
        "Generate text using OpenAI's open-weight GPT-OSS models (20B and 120B) on Amazon Bedrock. "
        "Optimized configuration for GPT-OSS models with proper streaming and parameter handling."
    )
    icon = "Amazon"
    name = "AmazonBedrockGPTOSSModel"
    beta = True

    inputs = [
        *LCModelComponent.get_base_inputs(),
        DropdownInput(
            name="model_id",
            display_name="Model ID",
            options=[
                "gpt-oss-20b-1:0",
                "gpt-oss-120b-1:0",
            ],
            value="gpt-oss-20b-1:0",
            combobox=True,
            info="Select GPT-OSS model or enter a custom OpenAI model ID. "
            "gpt-oss-20b-1:0: Lower latency, specialized tasks. "
            "gpt-oss-120b-1:0: Production, high-reasoning tasks.",
        ),
        SecretStrInput(
            name="aws_access_key_id",
            display_name="AWS Access Key ID",
            info="The access key for your AWS account. "
            "Usually set in Python code as the environment variable 'AWS_ACCESS_KEY_ID'.",
            value="AWS_ACCESS_KEY_ID",
            required=True,
        ),
        SecretStrInput(
            name="aws_secret_access_key",
            display_name="AWS Secret Access Key",
            info="The secret key for your AWS account. "
            "Usually set in Python code as the environment variable 'AWS_SECRET_ACCESS_KEY'.",
            value="AWS_SECRET_ACCESS_KEY",
            required=True,
        ),
        SecretStrInput(
            name="aws_session_token",
            display_name="AWS Session Token",
            advanced=True,
            info="The session key for your AWS account. "
            "Only needed for temporary credentials. "
            "Usually set in Python code as the environment variable 'AWS_SESSION_TOKEN'.",
            load_from_db=False,
        ),
        SecretStrInput(
            name="credentials_profile_name",
            display_name="Credentials Profile Name",
            advanced=True,
            info="The name of the profile to use from your "
            "~/.aws/credentials file. "
            "If not provided, the default profile will be used.",
            load_from_db=False,
        ),
        DropdownInput(
            name="region_name",
            display_name="Region Name",
            value="us-east-1",
            options=AWS_REGIONS,
            info="The AWS region where your Bedrock resources are located. "
            "GPT-OSS models may be available in specific regions only.",
        ),
        MessageTextInput(
            name="endpoint_url",
            display_name="Endpoint URL",
            advanced=True,
            info="The URL of the Bedrock endpoint to use.",
        ),
        # Model-specific parameters optimized for GPT-OSS
        FloatInput(
            name="temperature",
            display_name="Temperature",
            value=0.7,
            info="Controls randomness in output. Higher values make output more random. Range: 0.0-1.0",
            advanced=True,
        ),
        IntInput(
            name="max_tokens",
            display_name="Max Completion Tokens",
            value=1000,
            info="Maximum number of tokens to generate in the response. GPT-OSS supports up to 128K context.",
            advanced=True,
        ),
        FloatInput(
            name="top_p",
            display_name="Top P",
            value=0.9,
            info="Nucleus sampling parameter. Controls diversity of output. Range: 0.0-1.0",
            advanced=True,
        ),
        BoolInput(
            name="disable_streaming",
            display_name="Disable Streaming",
            value=True,
            info="GPT-OSS models may require streaming to be disabled. "
            "Keep this enabled (True) if you encounter 'No generation chunks' errors.",
            advanced=True,
        ),
        DictInput(
            name="model_kwargs",
            display_name="Additional Model Parameters",
            advanced=True,
            is_list=True,
            info="Additional model-specific parameters for fine-tuning behavior. "
            "These will be passed directly to the Bedrock InvokeModel API.",
        ),
    ]

    def build_model(self) -> LanguageModel:  # type: ignore[type-var]
        try:
            from langchain_aws import ChatBedrock
        except ImportError as e:
            msg = "langchain_aws is not installed. Please install it with `pip install langchain_aws`."
            raise ImportError(msg) from e

        try:
            import boto3
        except ImportError as e:
            msg = "boto3 is not installed. Please install it with `pip install boto3`."
            raise ImportError(msg) from e

        # Create boto3 session with credentials
        if self.aws_access_key_id or self.aws_secret_access_key:
            try:
                session = boto3.Session(
                    aws_access_key_id=self.aws_access_key_id,
                    aws_secret_access_key=self.aws_secret_access_key,
                    aws_session_token=self.aws_session_token,
                )
            except Exception as e:
                msg = f"Could not create a boto3 session: {e}"
                raise ValueError(msg) from e
        elif self.credentials_profile_name:
            session = boto3.Session(profile_name=self.credentials_profile_name)
        else:
            session = boto3.Session()

        # Configure boto3 client
        client_params = {}
        if self.endpoint_url:
            client_params["endpoint_url"] = self.endpoint_url
        if self.region_name:
            client_params["region_name"] = self.region_name

        boto3_client = session.client("bedrock-runtime", **client_params)

        # Prepare model kwargs optimized for GPT-OSS
        model_kwargs = {}

        # Add temperature
        if hasattr(self, "temperature") and self.temperature is not None:
            model_kwargs["temperature"] = self.temperature

        # Add max_tokens (GPT-OSS uses max_completion_tokens)
        if hasattr(self, "max_tokens") and self.max_tokens is not None:
            model_kwargs["max_completion_tokens"] = self.max_tokens

        # Add top_p
        if hasattr(self, "top_p") and self.top_p is not None:
            model_kwargs["top_p"] = self.top_p

        # Merge additional user-provided model_kwargs
        if hasattr(self, "model_kwargs") and self.model_kwargs:
            for field in self.model_kwargs:
                if isinstance(field, dict):
                    model_kwargs.update(field)

        # Determine streaming setting
        # GPT-OSS models may have issues with streaming, so default to disabled
        streaming_enabled = not self.disable_streaming if hasattr(self, "disable_streaming") else False

        try:
            output = ChatBedrock(
                client=boto3_client,
                model_id=self.model_id,
                region_name=self.region_name,
                model_kwargs=model_kwargs if model_kwargs else None,
                endpoint_url=self.endpoint_url if hasattr(self, "endpoint_url") else None,
                streaming=streaming_enabled,
            )
        except Exception as e:
            error_details = str(e)
            msg = (
                f"Could not initialize ChatBedrock for GPT-OSS model '{self.model_id}': {error_details}. "
                f"Common issues: 1) Model not available in region '{self.region_name}', "
                f"2) AWS credentials lack bedrock:InvokeModel permission, "
                f"3) Model ID is incorrect. "
                f"Try: Verify model availability in AWS Bedrock console."
            )
            raise ValueError(msg) from e

        return output
