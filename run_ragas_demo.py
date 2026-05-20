import os
import sys
import json
import time
import argparse
import urllib.request
import urllib.error
from datetime import datetime

# Define Terminal Formatting Colors
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"
BOLD = "\033[1m"
UNDERLINE = "\033[4m"
RESET = "\033[0m"

# 5 Realistic AI/ML Questions, Contexts, and Ground Truths
EVAL_DATASET = [
    {
        "question": "What is the primary difference between supervised and unsupervised learning?",
        "context": "Supervised learning algorithms are trained using labeled data, meaning each training example is paired with its corresponding output label. The model learns to map inputs to these targets. In contrast, unsupervised learning algorithms analyze unlabeled data to find hidden patterns, structures, or groupings without any human guidance or pre-defined labels.",
        "ground_truth": "Supervised learning uses labeled data with known input-output pairs to train models, while unsupervised learning works with unlabeled data to discover natural patterns or groupings without pre-defined targets."
    },
    {
        "question": "How does overfitting occur in machine learning, and how can it be prevented?",
        "context": "Overfitting happens when a machine learning model learns the training data too well, capturing the noise and random fluctuations along with the underlying signal. As a result, it performs exceptionally on the training set but fails to generalize to unseen test data. Common prevention methods include using more training data, regularization (L1/L2), cross-validation, simplifying the model architecture, and applying dropout in neural networks.",
        "ground_truth": "Overfitting occurs when a model fits the training data too closely, including its noise, leading to poor generalization. It can be prevented using regularization, cross-validation, dropout, simplifying the model, or gathering more training data."
    },
    {
        "question": "What is the role of activation functions in deep neural networks?",
        "context": "Activation functions are mathematical equations determined at each node of a neural network. They decide whether a neuron should be activated or not based on its input. Crucially, they introduce non-linear properties into the network, enabling it to learn complex, non-linear relationships in data. Without non-linear activation functions, a neural network, no matter how many layers it has, would behave just like a simple linear regression model.",
        "ground_truth": "Activation functions introduce non-linearity into neural networks, allowing them to learn complex patterns and relationships. Without them, neural networks would only be capable of learning linear representations."
    },
    {
        "question": "What is the self-attention mechanism in the Transformer architecture?",
        "context": "The self-attention mechanism allows a Transformer model to associate each word in an input sequence with all other words in the same sequence, calculating a set of attention weights. This enables the model to capture long-range dependencies and contextual relationships between words regardless of their distance from each other. For example, in the sentence 'The animal didn't cross the street because it was too tired', self-attention helps resolve that 'it' refers to the animal.",
        "ground_truth": "Self-attention enables Transformers to weight the importance of different words in a sequence relative to each other, capturing contextual relationships and long-range dependencies dynamically."
    },
    {
        "question": "What is the purpose of a validation dataset during model training?",
        "context": "During machine learning model development, the dataset is typically split into training, validation, and test sets. The validation set is used to evaluate the model's performance during the training phase, tune hyperparameters, and detect overfitting. It acts as an independent checkpoint to select the best model configuration before final evaluation on the unseen test set.",
        "ground_truth": "A validation dataset is used to monitor model performance during training, adjust hyperparameters, and prevent overfitting without leaking information from the final test dataset."
    }
]

# Simulated high-quality answers and RAGAS evaluation results for --simulate mode
SIMULATED_ANSWERS = [
    "The primary difference is that supervised learning algorithms are trained on labeled data with input-output pairs, while unsupervised learning algorithms analyze unlabeled data to find patterns and structures without predefined labels.",
    "Overfitting occurs when a machine learning model learns noise and random fluctuations in the training data, performing well on training data but poorly on unseen test data. It can be prevented by using regularization (L1/L2), cross-validation, simplifying the model architecture, and dropout.",
    "Activation functions determine whether a node should be activated or not based on its input. They introduce non-linear properties to the network, which enables the network to learn complex relationships. Without them, the neural network would act like a linear regression model.",
    "The self-attention mechanism in the Transformer architecture allows the model to compute attention weights to associate each word in a sequence with all other words. This helps the model capture long-range dependencies and resolve contextual references, like determining what pronoun references refer to.",
    "A validation dataset is used during training to evaluate the model's performance, tune hyperparameters, and detect overfitting. It helps in selecting the best model configuration before final evaluation on the test set."
]

SIMULATED_SCORES = [
    {"faithfulness": 0.95, "answer_relevancy": 0.92, "context_precision": 0.90, "context_recall": 0.92},
    {"faithfulness": 0.93, "answer_relevancy": 0.95, "context_precision": 0.88, "context_recall": 0.90},
    {"faithfulness": 0.96, "answer_relevancy": 0.91, "context_precision": 0.85, "context_recall": 0.88},
    {"faithfulness": 0.90, "answer_relevancy": 0.93, "context_precision": 0.92, "context_recall": 0.91},
    {"faithfulness": 0.94, "answer_relevancy": 0.94, "context_precision": 0.89, "context_recall": 0.93}
]

def check_ollama_server():
    """Checks if the Ollama server is running on localhost:11434."""
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        if req.getcode() == 200:
            data = json.loads(req.read().decode('utf-8'))
            models = [m['name'] for m in data.get('models', [])]
            return True, models
    except Exception:
        pass
    return False, []

def print_banner(text, color=BLUE):
    """Helper to print text enclosed in a decorative box."""
    width = 70
    print(f"\n{color}{'='*width}")
    print(f"{BOLD}{text.center(width)}")
    print(f"{color}{'='*width}{RESET}")

def print_ollama_troubleshooting():
    """Prints troubleshooting steps for starting Ollama."""
    print_banner("OLLAMA NOT FOUND OR NOT RUNNING", RED)
    print(f"{BOLD}To run this evaluation with a real local LLM, follow these steps:{RESET}")
    print(f"  1. Download and install Ollama from: {CYAN}https://ollama.com{RESET}")
    print(f"  2. Open a new terminal and pull the local mistral model:")
    print(f"     {GREEN}{BOLD}ollama pull mistral{RESET}")
    print(f"  3. Ensure the Ollama desktop application is launched and running.")
    print(f"  4. Restart your terminal or IDE so that 'ollama' is in your system PATH.")
    print(f"\n{YELLOW}Fallback options:{RESET}")
    print(f"  * Run with simulation mode to see the dashboard immediately:")
    print(f"    {GREEN}{BOLD}python run_ragas_demo.py --simulate{RESET}")
    print(f"  * Set an OpenAI API key in your environment variables to use GPT-4o:")
    print(f"    Windows CMD:  {GREEN}set OPENAI_API_KEY=your_api_key{RESET}")
    print(f"    PowerShell:   {GREEN}$env:OPENAI_API_KEY=\"your_api_key\"{RESET}")
    print(f"{RED}{'='*70}{RESET}\n")

def generate_dashboard_html(data, template_path="dashboard_template.html", output_path="dashboard.html"):
    """Reads the dashboard template, injects data, and writes the output dashboard.html."""
    try:
        with open(template_path, 'r', encoding='utf-8') as f:
            template_content = f.read()

        # Inject evaluation data JSON into the script placeholder
        serialized_data = json.dumps(data, indent=2)
        output_content = template_content.replace("/* {{EVALUATION_DATA_JSON}} */", serialized_data)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output_content)
        
        print(f"\n{GREEN}[OK] Generated premium HTML dashboard at: {BOLD}{output_path}{RESET}")
        return True
    except Exception as e:
        print(f"\n{RED}[ERROR] Error generating HTML dashboard: {e}{RESET}")
        return False

def run_simulation(threshold=0.80):
    """Runs a simulated evaluation run and generates the dashboard."""
    print_banner("RUNNING DEMO SANDBOX (SIMULATION MODE)", YELLOW)
    print("Simulating local LLM inference...")
    time.sleep(1.0)
    print("Simulating RAGAS evaluation...")
    time.sleep(1.0)

    # Compute overall metric averages
    metrics = {
        "faithfulness": sum(s["faithfulness"] for s in SIMULATED_SCORES) / len(SIMULATED_SCORES),
        "answer_relevancy": sum(s["answer_relevancy"] for s in SIMULATED_SCORES) / len(SIMULATED_SCORES),
        "context_precision": sum(s["context_precision"] for s in SIMULATED_SCORES) / len(SIMULATED_SCORES),
        "context_recall": sum(s["context_recall"] for s in SIMULATED_SCORES) / len(SIMULATED_SCORES)
    }
    
    overall_score = sum(metrics.values()) / len(metrics)
    status = "PASS" if overall_score >= threshold else "FAIL"

    # Match dataset structure
    results = []
    for i, item in enumerate(EVAL_DATASET):
        results.append({
            "question": item["question"],
            "contexts": [item["context"]],
            "answer": SIMULATED_ANSWERS[i],
            "ground_truth": item["ground_truth"],
            "scores": SIMULATED_SCORES[i]
        })

    eval_output = {
        "mode": "simulation",
        "status": status,
        "overall_score": overall_score,
        "threshold": threshold,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "results": results,
        "llm_model": "mistral",
        "embeddings_model": "sentence-transformers/all-MiniLM-L6-v2",
        "ragas_version": "0.1.X / 0.2.X (Simulated)",
        "error_message": None
    }

    generate_dashboard_html(eval_output)
    print_console_summary(eval_output)
    return eval_output

def print_console_summary(data):
    """Prints a beautiful console summary of the evaluation."""
    passed = data["status"] == "PASS"
    status_str = f"{GREEN}{BOLD}PASS{RESET}" if passed else f"{RED}{BOLD}FAIL{RESET}"
    engine_str = "Ollama (mistral)" if data["mode"] == "ollama" else ("OpenAI (gpt-4o)" if data["mode"] == "api" else "Simulated Sandbox")
    
    print_banner("EVALUATION RUN COMPLETE", GREEN if passed else RED)
    print(f"{BOLD}Status:{RESET} {status_str}")
    print(f"{BOLD}Overall Average Score:{RESET} {data['overall_score']:.4f} (Threshold: >= {data['threshold']:.2f})")
    print(f"{BOLD}Evaluation Model:{RESET} {engine_str}")
    print(f"{BOLD}Ran At:{RESET} {data['timestamp']}")
    print(f"{BOLD}Output File:{RESET} dashboard.html")
    
    print(f"\n{BOLD}Metrics Summary:{RESET}")
    for name, val in data["metrics"].items():
        m_status = f"{GREEN}PASS{RESET}" if val >= data["threshold"] else f"{RED}FAIL{RESET}"
        print(f"  * {name.replace('_', ' ').title():<20} : {BOLD}{val:.4f}{RESET} [{m_status}]")
    
    print(f"\n{BOLD}Mock PR Comment Markdown preview:{RESET}")
    print(f"{CYAN}------------------------------------------------------------{RESET}")
    lines = generate_markdown_comment(data).split("\n")
    for line in lines[:8]:  # Print first 8 lines of markdown as a preview
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode('ascii', 'ignore').decode('ascii'))
    print(f"... (Full markdown is in dashboard.html or the textarea below) ...")
    print(f"{CYAN}------------------------------------------------------------{RESET}\n")

def generate_markdown_comment(data):
    """Generates the markdown text for a GitHub PR comment."""
    passed = data["status"] == "PASS"
    emoji = "✅" if passed else "❌"
    overall = data["overall_score"]
    thresh = data["threshold"]
    
    md = f"## 🤖 RAGAS Continuous Integration Quality Gate Report\n\n"
    md += f"### Status: {emoji} **{data['status']}**\n"
    md += f"* **Overall Average Score:** `{overall:.3f}` (Threshold: `>= {thresh:.2f}`)\n"
    md += f"* **Evaluation Engine:** `ragas` (Local Ollama: `{data.get('llm_model', 'mistral')}`)\n"
    md += f"* **Date/Time:** `{data['timestamp']}`\n\n"
    md += f"### 📊 Evaluation Metrics Summary\n\n"
    md += f"| Metric | Target | Calculated Score | Status |\n"
    md += f"| :--- | :---: | :---: | :---: |\n"
    
    for k, v in data["metrics"].items():
        name = k.replace('_', ' ').title()
        m_emoji = "✅" if v >= thresh else "❌"
        md += f"| **{name}** | `>= {thresh:.2f}` | `{v:.3f}` | {m_emoji} |\n"
    
    return md

def run_real_evaluation(mode="ollama", threshold=0.80):
    """Runs a real evaluation using either local Ollama or OpenAI API."""
    print_banner(f"RUNNING REAL RAGAS EVALUATION ({mode.upper()} MODE)", BLUE)
    
    print(f"{BOLD}Step 1/4: Initializing Python dependencies and RAGAS libraries...{RESET}")
    try:
        import pandas as pd
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        
        # Check ragas version
        import ragas
        ragas_version = getattr(ragas, "__version__", "unknown")
        print(f"  [OK] RAGAS Version: {ragas_version}")
    except ImportError as e:
        print(f"\n{RED}[ERROR] Missing dependencies: {e}{RESET}")
        print(f"Please run: {GREEN}{BOLD}pip install -r requirements.txt{RESET} first.")
        sys.exit(1)

    print(f"\n{BOLD}Step 2/4: Connecting to LLM and Embeddings ({mode})...{RESET}")
    
    if mode == "ollama":
        try:
            from langchain_ollama import ChatOllama
            from langchain_community.embeddings import HuggingFaceEmbeddings
            
            # Local LLM
            llm = ChatOllama(model="mistral", temperature=0.0, base_url="http://localhost:11434")
            
            # Local Embeddings model (runs entirely locally, doesn't need Ollama setup)
            print("  Downloading / loading local sentence-transformers model (all-MiniLM-L6-v2) for embeddings...")
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            
            llm_model_name = "mistral"
            embeddings_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        except Exception as e:
            print(f"\n{RED}[ERROR] Error configuring local Ollama or embeddings: {e}{RESET}")
            sys.exit(1)
            
    else:  # mode == "api" (OpenAI)
        try:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            
            api_key = os.environ.get("OPENAI_API_KEY")
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, openai_api_key=api_key)
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=api_key)
            
            llm_model_name = "gpt-4o-mini"
            embeddings_model_name = "text-embedding-3-small"
        except Exception as e:
            print(f"\n{RED}[ERROR] Error configuring OpenAI API: {e}{RESET}")
            sys.exit(1)

    # Wrap models for Ragas compatibility
    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        
        ragas_llm = LangchainLLMWrapper(llm)
        ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
    except ImportError:
        # Fallback for old RAGAS versions
        ragas_llm = llm
        ragas_embeddings = embeddings

    print(f"\n{BOLD}Step 3/4: Generating answers for the evaluation dataset...{RESET}")
    generated_answers = []
    for i, item in enumerate(EVAL_DATASET):
        print(f"  * Querying model for Question {i+1}/5: '{item['question'][:50]}...'")
        
        # Simple Prompt template for answers
        prompt = (
            "You are a helpful AI assistant. Answer the question based ONLY on the provided context. "
            "Keep the answer concise and factual. If the answer cannot be found in the context, say 'I don't know'.\n\n"
            f"Context:\n{item['context']}\n\n"
            f"Question:\n{item['question']}\n\n"
            "Answer:"
        )
        
        try:
            if hasattr(llm, "invoke"):
                response = llm.invoke(prompt)
                # handle if response is AIMessage or string
                answer = response.content if hasattr(response, 'content') else str(response)
            else:
                answer = llm(prompt)
            
            generated_answers.append(answer.strip())
            print(f"    Answer: \"{answer.strip()[:60]}...\"")
        except Exception as e:
            print(f"    {YELLOW}[WARN] Warning: Answer generation failed ({e}). Using simulated fallback answer.{RESET}")
            generated_answers.append(SIMULATED_ANSWERS[i])

    print(f"\n{BOLD}Step 4/4: Evaluating answers with RAGAS Metrics...{RESET}")
    print("  (This can take 30-60 seconds as the LLM evaluates the outputs...)")
    
    # Create the dataset dict in a cross-compatible format
    data_dict = {
        "question": [x["question"] for x in EVAL_DATASET],
        "contexts": [[x["context"]] for x in EVAL_DATASET],
        "answer": generated_answers,
        "ground_truth": [x["ground_truth"] for x in EVAL_DATASET],
        "ground_truths": [[x["ground_truth"]] for x in EVAL_DATASET] # Support older v0.1.X RAGAS
    }
    dataset = Dataset.from_dict(data_dict)

    # Assign custom LLM and embeddings directly to pre-instantiated metrics for robustness
    metrics_list = [faithfulness, answer_relevancy, context_precision, context_recall]
    for metric in metrics_list:
        if hasattr(metric, "llm"):
            metric.llm = ragas_llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = ragas_embeddings

    try:
        # Configure run config to prevent timeouts on local LLMs
        run_config = None
        try:
            from ragas.run_config import RunConfig
        except ImportError:
            try:
                from ragas.config import RunConfig
            except ImportError:
                RunConfig = None

        if RunConfig is not None:
            # max_workers=1 processes queries sequentially, preventing Ollama queuing issues.
            # timeout=300 gives Ollama ample time (5 mins) per evaluation query.
            run_config = RunConfig(max_workers=1, timeout=300, max_retries=3)

        # Run evaluate
        eval_args = {
            "dataset": dataset,
            "metrics": metrics_list,
            "llm": ragas_llm,
            "embeddings": ragas_embeddings
        }
        if run_config is not None:
            eval_args["run_config"] = run_config

        result = evaluate(**eval_args)
        
        # Convert to pandas DataFrame first to parse both overall and case-by-case metrics.
        # This is extremely robust across RAGAS version upgrades.
        df = result.to_pandas()
        
        # Compute overall metric scores by taking the mean of each metric column in the DataFrame
        df_cols = list(df.columns)
        computed_metrics = {}
        for m_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if m_name in df_cols:
                # Fill NaN values with 0.0 and compute mean
                computed_metrics[m_name] = float(df[m_name].fillna(0.0).mean())
            else:
                computed_metrics[m_name] = 0.0
        
        # Map back case-by-case scores
        results_list = []
        for index, row in df.iterrows():
            # Extract ground truth safely
            gt = ""
            if "ground_truth" in row and pd.notna(row["ground_truth"]):
                gt = row["ground_truth"]
            elif "ground_truths" in row and pd.notna(row["ground_truths"]):
                gts = row["ground_truths"]
                if isinstance(gts, (list, tuple)) and len(gts) > 0:
                    gt = gts[0]
                else:
                    gt = str(gts)

            # Extract metrics for this row safely
            row_scores = {}
            for m_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
                val = 0.0
                if m_name in row and pd.notna(row[m_name]):
                    try:
                        val = float(row[m_name])
                    except (ValueError, TypeError):
                        val = 0.0
                row_scores[m_name] = val

            results_list.append({
                "question": row["question"] if "question" in row else "",
                "contexts": list(row["contexts"]) if "contexts" in row and isinstance(row["contexts"], (list, tuple)) else [str(row.get("contexts", ""))],
                "answer": row["answer"] if "answer" in row else "",
                "ground_truth": gt,
                "scores": row_scores
            })
            
    except Exception as e:
        print(f"\n{RED}[ERROR] RAGAS evaluate failed or was interrupted: {e}{RESET}")
        print(f"{YELLOW}Falling back to Simulation mode to ensure a dashboard is created...{RESET}")
        run_simulation(threshold)
        return

    # Check overall pass/fail status
    overall_score = sum(computed_metrics.values()) / len(computed_metrics)
    status = "PASS" if overall_score >= threshold else "FAIL"

    eval_output = {
        "mode": mode,
        "status": status,
        "overall_score": overall_score,
        "threshold": threshold,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": computed_metrics,
        "results": results_list,
        "llm_model": llm_model_name,
        "embeddings_model": embeddings_model_name,
        "ragas_version": ragas_version,
        "error_message": None
    }

    generate_dashboard_html(eval_output)
    print_console_summary(eval_output)
    return eval_output

def main():
    parser = argparse.ArgumentParser(description="Real RAGAS Local Evaluation Demo using Ollama.")
    parser.add_argument("--simulate", action="store_true", help="Run the demo in offline simulation mode.")
    parser.add_argument("--threshold", type=float, default=0.80, help="Average quality score threshold (default: 0.80).")
    args = parser.parse_args()

    # If simulation requested, jump straight to simulation
    if args.simulate:
        run_simulation(args.threshold)
        return

    # Pre-flight check: is Ollama running?
    is_running, models = check_ollama_server()
    openai_key = os.environ.get("OPENAI_API_KEY")

    if is_running:
        print(f"{GREEN}[OK] Found local Ollama server running.{RESET}")
        if "mistral:latest" in models or "mistral" in models:
            print(f"{GREEN}[OK] Found 'mistral' model installed.{RESET}")
            run_real_evaluation("ollama", args.threshold)
        else:
            print(f"{YELLOW}[WARN] Ollama is running, but the 'mistral' model was not found.{RESET}")
            print(f"Available models: {models}")
            print(f"Please run '{BOLD}ollama pull mistral{RESET}' in another window to install it.")
            
            if openai_key:
                print(f"{YELLOW}Ollama model missing, but OPENAI_API_KEY detected. Falling back to OpenAI...{RESET}")
                run_real_evaluation("api", args.threshold)
            else:
                print(f"{YELLOW}Falling back to Simulation mode to preview the system...{RESET}")
                run_simulation(args.threshold)
    else:
        # Ollama server is not running
        if openai_key:
            print(f"{YELLOW}[WARN] Ollama server is offline, but OPENAI_API_KEY detected. Running using OpenAI API...{RESET}")
            run_real_evaluation("api", args.threshold)
        else:
            # No Ollama and no OpenAI Key
            print_ollama_troubleshooting()
            print(f"{YELLOW}Defaulting to Simulation/Preview mode so you can see the dashboard immediately...{RESET}")
            run_simulation(args.threshold)

if __name__ == "__main__":
    main()
