"""Date transformation using LLM for normalizing Greek dates.

This module uses Azure OpenAI or OpenAI to transform various Greek date formats
into a standardized DD/MM/YYYY format.
"""

import asyncio
import logging
import re
from datetime import datetime
from typing import Optional, Tuple

try:
    import semantic_kernel as sk
    from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
    SEMANTIC_KERNEL_AVAILABLE = True
except ImportError:
    SEMANTIC_KERNEL_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Semantic Kernel not installed. LLM date transformation unavailable.")

logger = logging.getLogger(__name__)


# Greek date transformation prompt
GREEK_DATE_PROMPT = """
You are a helpful date formatting Assistant.
The user gives an input that might include a date in Greek.
The sole purpose and goal of the Assistant is to identify the date and then properly reformat it.

Extract the correct date from the textual information. Only if the textual information is not good, use the numbers from the parentheses.
Prioritize the date written periphrastic.
Reply only with the date in the format DD/MM/YYYY.
Do not include any other text in your reply.

If the day or month of the date are missing use 00 instead.
If the text does not contain a date return an empty string.

Continue the chat below with a single reply:

user: δωδεκάτη ( 42 ) του μηνός Μαρτίου ( 3 ) του έτους δυο χιλιάδες οκτώ ( 2008 )
Assistant: 12/03/2008
user: δεκατη { ( 10 } του μηνος αυγουστου ( 6 } του ετους δυο χιλιαδεσ εξι ( 2006 )
Assistant: 10/08/2006
user: εβδομη ( 1 του μηνος αυγουστου ( 6. 3 ) του ετους δυο χιλιαδες οκτω ( 2006 )
Assistant: 07/08/2008
user: 2.7.2017, 38600 / β
Assistant: 02/07/2017
user: ιουνιου 2011
Assistant: 01/06/2011
user: π / 12 /1998
Assistant: 00/12/1998

user: {{$extracted_date}}
Assistant:
"""


def validate_date(
    date_string: str,
    date_format: str = "%d/%m/%Y",
    min_year: int = 1950,
    max_year: int = 2030
) -> bool:
    """
    Validate a date string.

    Args:
        date_string: Date string to validate
        date_format: Expected format
        min_year: Minimum valid year
        max_year: Maximum valid year

    Returns:
        True if valid, False otherwise
    """
    try:
        date_obj = datetime.strptime(date_string, date_format)
        if min_year <= date_obj.year <= max_year:
            return True
        return False
    except ValueError:
        return False


def add_zero_if_necessary(date: str) -> str:
    """
    Add leading zeros to day/month if needed.

    Args:
        date: Date string in format D/M/YYYY or DD/MM/YYYY

    Returns:
        Date string with leading zeros: DD/MM/YYYY

    Example:
        >>> add_zero_if_necessary("5/3/2020")
        "05/03/2020"
    """
    parts = date.split("/")
    if len(parts) != 3:
        return date

    day, month, year = parts

    if len(day) == 1:
        day = "0" + day
    if len(month) == 1:
        month = "0" + month

    return f"{day}/{month}/{year}"


class GreekDateTransformer:
    """
    Transform Greek dates to DD/MM/YYYY format using LLM.

    This class provides methods to normalize various Greek date formats
    (both textual and numeric) into a standard format.
    """

    def __init__(
        self,
        model_name: str = "gpt-4",
        api_key: Optional[str] = None,
        api_endpoint: Optional[str] = None,
        temperature: float = 0.2,
        max_attempts: int = 10
    ):
        """
        Initialize the date transformer.

        Args:
            model_name: Model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
            api_key: Azure OpenAI API key
            api_endpoint: Azure OpenAI endpoint URL
            temperature: LLM temperature (lower = more deterministic)
            max_attempts: Maximum retry attempts for API calls
        """
        if not SEMANTIC_KERNEL_AVAILABLE:
            raise ImportError("semantic-kernel not installed. Install with: pip install semantic-kernel")

        if not api_key:
            raise ValueError("API key required for LLM date transformation")
        if not api_endpoint:
            raise ValueError("API endpoint required for Azure OpenAI")

        self.model_name = model_name
        self.api_key = api_key
        self.api_endpoint = api_endpoint
        self.temperature = temperature
        self.max_attempts = max_attempts

        # Initialize Semantic Kernel
        self.kernel = sk.Kernel()
        self.kernel.add_chat_service(
            "chat_completion",
            AzureChatCompletion(model_name, api_endpoint, api_key=api_key)
        )

        # Create semantic function for date transformation
        self.date_function = self.kernel.create_semantic_function(
            prompt_template=GREEK_DATE_PROMPT,
            description="Transform Greek dates to DD/MM/YYYY format",
            max_tokens=20,
            temperature=temperature,
            top_p=0.8
        )

        logger.info(f"Initialized GreekDateTransformer with model: {model_name}")

    async def _get_llm_response(self, date_text: str) -> Optional[str]:
        """
        Get LLM response for date transformation.

        Args:
            date_text: Greek date text to transform

        Returns:
            Transformed date or None on error
        """
        context = self.kernel.create_new_context()
        context["extracted_date"] = date_text

        result = await self.kernel.run_async(
            self.date_function,
            input_context=context
        )

        if result.error_occurred:
            logger.error(f"LLM error: {result.last_error_description}")
            return None

        return result.result if result.result else None

    def transform_date(
        self,
        date_text: str,
        date_format: str = "%d/%m/%Y"
    ) -> Tuple[str, bool]:
        """
        Transform a Greek date to DD/MM/YYYY format.

        This method tries several strategies:
        1. Direct format recognition (DD/MM/YYYY, DD.MM.YYYY, DD-MM-YYYY)
        2. Numeric 8-digit format (DDMMYYYY)
        3. LLM transformation for complex Greek text

        Args:
            date_text: Date text to transform
            date_format: Target date format (default: DD/MM/YYYY)

        Returns:
            Tuple of (transformed_date, used_cache)
            - transformed_date: Date in DD/MM/YYYY or "00/00/0000" if invalid
            - used_cache: Whether LLM was used (for caching purposes)

        Example:
            >>> transformer = GreekDateTransformer(api_key="...", api_endpoint="...")
            >>> date, cached = transformer.transform_date("15 Μαρτίου 2020")
            >>> print(date)
            "15/03/2020"
        """
        date_text = date_text.strip()
        used_llm = False

        # Check if empty or only symbols
        if not date_text or not bool(re.search(r"[\d\w]", date_text)):
            return "00/00/0000", used_llm

        # Strategy 1: Already in DD/MM/YYYY format
        if validate_date(date_text.replace(" ", ""), "%d/%m/%Y"):
            return add_zero_if_necessary(date_text.replace(" ", "")), used_llm

        # Strategy 2: DD.MM.YYYY format
        if validate_date(date_text.replace(" ", ""), "%d.%m.%Y"):
            return add_zero_if_necessary(date_text.replace(" ", "").replace(".", "/")), used_llm

        # Strategy 3: DD-MM-YYYY format
        if validate_date(date_text.replace(" ", ""), "%d-%m-%Y"):
            return add_zero_if_necessary(date_text.replace(" ", "").replace("-", "/")), used_llm

        # Strategy 4: 8-digit numeric (DDMMYYYY)
        if len(date_text) == 8 and date_text.isdigit():
            formatted = f"{date_text[:2]}/{date_text[2:4]}/{date_text[4:]}"
            if validate_date(formatted, date_format):
                return formatted, used_llm

        # Strategy 5: Use LLM for complex Greek text
        logger.debug(f"Using LLM to transform: {date_text}")
        used_llm = True

        for attempt in range(self.max_attempts):
            try:
                response = asyncio.run(self._get_llm_response(date_text))

                if response and bool(re.search(r"\d", response)):
                    # Validate LLM response
                    if validate_date(response, date_format):
                        return add_zero_if_necessary(response), used_llm

                    # Try without leading zeros
                    cleaned = response.strip().replace(" ", "")
                    if validate_date(cleaned, date_format):
                        return add_zero_if_necessary(cleaned), used_llm

            except Exception as e:
                logger.warning(f"LLM attempt {attempt + 1} failed: {e}")
                if attempt < self.max_attempts - 1:
                    asyncio.sleep(2)  # Wait before retry
                continue

        # All strategies failed
        logger.warning(f"Could not transform date: {date_text}")
        return "00/00/0000", used_llm
