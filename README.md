## Environment Setup

Before running the project, you need to configure the environment
variables for the OpenRouter API.

### Step 1: Create a `.env` File

Create a file named `.env` in the root directory of the project.


### Step 2: Configure Environment Variables

Open the `.env` file and add the following configuration:

```env
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
```

### Step 3: Obtain an OpenRouter API Key

1. Visit [OpenRouter](https://openrouter.ai/).
2. Sign up or log in to your account.
3. Navigate to the [API Keys](https://openrouter.ai/keys) section.
4. Create a new API key.
5. Replace `your_api_key_here` in the `.env` file with your actual API key.

## Running the Project

After installing the required dependencies and configuring the `.env`
file, run the following command from the project root directory:

```bash
python main.py --case-index 0 --strategy ig_gini --turns 2 --no-early-stopping --resume

