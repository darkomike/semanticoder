# 📊 SemantiCoder Training Data Overview

## 🎯 What Data is SemantiCoder Trained On?

SemantiCoder uses a **multi-stage training approach** with different types of data for each stage:

### 🏗️ **Stage 1: Pretraining Data**
**Large-scale JavaScript/TypeScript code corpora**

- **Format**: Raw source code files (.js, .ts, .tsx, .jsx)
- **Sources**: 
  - Open source repositories (GitHub, npm packages)
  - Code databases (CodeSearchNet, The Stack, etc.)
  - JavaScript/TypeScript codebases
- **Size**: Millions of code files
- **Purpose**: Learn general code representations and patterns

### 🎯 **Stage 2: Supervised Fine-tuning Data**
**Curated mutation examples with labels**

- **Format**: JSON/JSONL files with mutation pairs
- **Structure**:
```json
{
  "original_code": "function add(a, b) { return a + b; }",
  "mutated_code": "function add(a, b) { return a - b; }",
  "mutation_type": "arithmetic_operator",
  "is_valid": true,
  "confidence_score": 0.95,
  "ast_data": {...},
  "language": "javascript"
}
```
- **Sources**: 
  - Traditional mutation testing tools output
  - Hand-curated mutation examples
  - Automatically generated mutations with validation
- **Size**: Hundreds of thousands of mutation pairs

### 🚀 **Stage 3: Reinforcement Learning Data**
**Test execution feedback for quality optimization**

- **Format**: Mutation results with test outcomes
- **Structure**:
```json
{
  "mutation": {...},
  "test_results": {
    "killed": true,
    "tests_run": 150,
    "tests_failed": 12,
    "execution_time": 2.3
  },
  "reward_score": 0.8
}
```
- **Purpose**: Learn to generate high-quality mutations that are killed by tests

## 📁 **Expected Data Directory Structure**

```
training_data/
├── pretraining/
│   ├── javascript/
│   │   ├── repo1/
│   │   │   ├── src/
│   │   │   │   ├── file1.js
│   │   │   │   └── file2.js
│   │   └── repo2/
│   └── typescript/
│       ├── project1/
│       └── project2/
├── supervised/
│   ├── mutations.jsonl
│   ├── high_quality.json
│   └── validated_pairs.jsonl
└── reinforcement/
    ├── test_results.jsonl
    └── feedback_data.json
```

## 🔧 **Data Processing Pipeline**

### **1. Code Parsing & Feature Extraction**
```python
# Each code file is processed to extract:
{
  "source_code": "original code text",
  "ast_data": "abstract syntax tree",
  "tokens": ["list", "of", "tokens"],
  "type_info": "type annotations and inferences",
  "language": "javascript|typescript",
  "complexity_metrics": {...}
}
```

### **2. Multi-Modal Encoding**
- **Code tokens**: Semantic meaning from transformers
- **AST structure**: Syntactic relationships  
- **Type information**: Semantic constraints
- **Context**: Surrounding code patterns

### **3. Training Objectives**

#### **Pretraining (Unsupervised)**
- **Masked Language Modeling**: Predict masked code tokens
- **Next Sentence Prediction**: Understand code structure
- **AST Structure Prediction**: Learn syntactic relationships

#### **Supervised Fine-tuning**
- **Mutation Generation**: Generate valid mutations
- **Quality Classification**: Predict mutation quality
- **Type Preservation**: Maintain semantic correctness

#### **Reinforcement Learning**
- **Test Killing Reward**: Higher reward for mutations killed by tests
- **Semantic Preservation**: Penalty for breaking semantics
- **Diversity Bonus**: Reward for generating diverse mutations

## 📊 **Data Sources & Collection**

### **Public Datasets**
- **CodeSearchNet**: Multi-language code search dataset
- **The Stack**: Large-scale code dataset from permissive repositories
- **JavaScript/TypeScript repositories** from GitHub
- **npm package sources**: Real-world JavaScript modules

### **Synthetic Data Generation**
- **Traditional mutation operators**: Generate baseline mutations
- **Template-based mutations**: Rule-based mutation patterns
- **AST-based transformations**: Syntax-aware modifications

### **Quality Assurance**
- **Syntax validation**: All mutations must be syntactically valid
- **Type checking**: TypeScript mutations must pass type checking
- **Test execution**: Validate mutations against test suites
- **Manual review**: High-quality examples are manually curated

## 🎯 **Training Data Requirements**

### **Minimum Data for Training**
- **Pretraining**: 10M+ lines of code
- **Supervised**: 100K+ mutation pairs  
- **RL**: 10K+ test execution results

### **Recommended Data for Production**
- **Pretraining**: 100M+ lines of code
- **Supervised**: 1M+ mutation pairs
- **RL**: 100K+ test execution results

## 🔄 **Data Collection Workflow**

1. **Repository Mining**: Collect JavaScript/TypeScript repositories
2. **Code Filtering**: Remove duplicates, low-quality code
3. **AST Parsing**: Extract syntactic structure
4. **Mutation Generation**: Create mutation examples
5. **Test Validation**: Execute tests against mutations
6. **Quality Scoring**: Rate mutation effectiveness
7. **Dataset Compilation**: Organize into training format

This multi-stage, multi-modal training approach enables SemantiCoder to generate semantically-aware, high-quality mutations that are significantly more effective than traditional syntactic mutation testing! 🚀
