"""
Data processing utilities for SemantiCoder.

This module handles parsing, tokenization, and dataset creation for JavaScript/TypeScript code.
"""

import json
import subprocess
import tempfile
import ast
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass
import logging

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from ..utils import Logger


logger = Logger(__name__)


@dataclass
class ParsedCode:
    """Container for parsed code information."""
    source_code: str
    ast_data: Dict[str, Any]
    tokens: List[str]
    language: str
    file_path: Optional[str] = None
    syntax_errors: List[str] = None
    type_info: Optional[Dict[str, Any]] = None


class JavaScriptParser:
    """Parser for JavaScript code using Node.js and AST parsers."""
    
    def __init__(self, parser_type: str = "espree"):
        """
        Initialize JavaScript parser.
        
        Args:
            parser_type: Type of parser to use ('espree', 'babel', 'acorn')
        """
        self.parser_type = parser_type
        self.node_script = self._create_parser_script()
        self._validate_node_environment()
    
    def _validate_node_environment(self):
        """Validate that Node.js environment is available."""
        try:
            result = subprocess.run(
                ["node", "--version"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError("Node.js not available")
            logger.info(f"Node.js version: {result.stdout.strip()}")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            raise RuntimeError("Node.js not found or not accessible")
    
    def _create_parser_script(self) -> str:
        """Create Node.js script for parsing JavaScript."""
        script = """
const fs = require('fs');

// Try to load the parser
let parser;
try {
    // Try different parsers based on availability
    if (process.argv[3] === 'babel') {
        const babel = require('@babel/parser');
        parser = {
            parse: (code) => babel.parse(code, {
                sourceType: 'module',
                allowImportExportEverywhere: true,
                allowReturnOutsideFunction: true,
                plugins: [
                    'jsx',
                    'typescript',
                    'decorators-legacy',
                    'classProperties',
                    'asyncGenerators',
                    'functionBind',
                    'exportDefaultFrom',
                    'exportNamespaceFrom',
                    'dynamicImport',
                    'nullishCoalescingOperator',
                    'optionalChaining'
                ]
            })
        };
    } else if (process.argv[3] === 'acorn') {
        const acorn = require('acorn');
        parser = {
            parse: (code) => acorn.parse(code, {
                ecmaVersion: 2022,
                sourceType: 'module',
                allowReturnOutsideFunction: true
            })
        };
    } else {
        // Default to espree
        const espree = require('espree');
        parser = {
            parse: (code) => espree.parse(code, {
                ecmaVersion: 2022,
                sourceType: 'module',
                ecmaFeatures: {
                    jsx: true,
                    globalReturn: true
                }
            })
        };
    }
} catch (e) {
    console.error(JSON.stringify({
        error: 'Parser not available: ' + e.message,
        available_parsers: []
    }));
    process.exit(1);
}

// Read input file
const inputFile = process.argv[2];
const parserType = process.argv[3] || 'espree';

try {
    const code = fs.readFileSync(inputFile, 'utf8');
    
    // Parse the code
    const ast = parser.parse(code);
    
    // Extract additional information
    const result = {
        ast: ast,
        parser_type: parserType,
        source_length: code.length,
        line_count: code.split('\\n').length,
        syntax_errors: []
    };
    
    console.log(JSON.stringify(result));
} catch (error) {
    const result = {
        ast: null,
        parser_type: parserType,
        syntax_errors: [{
            message: error.message,
            line: error.loc ? error.loc.line : null,
            column: error.loc ? error.loc.column : null
        }],
        error: error.message
    };
    
    console.log(JSON.stringify(result));
}
"""
        return script
    
    def parse(self, source_code: str, file_path: Optional[str] = None) -> ParsedCode:
        """
        Parse JavaScript source code.
        
        Args:
            source_code: JavaScript source code to parse
            file_path: Optional path to source file
            
        Returns:
            ParsedCode object with parsing results
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False) as f:
            f.write(source_code)
            f.flush()
            
            try:
                # Run Node.js parser
                result = subprocess.run(
                    ["node", "-e", self.node_script, f.name, self.parser_type],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode != 0:
                    logger.error(f"Parser failed: {result.stderr}")
                    return ParsedCode(
                        source_code=source_code,
                        ast_data={},
                        tokens=[],
                        language="javascript",
                        file_path=file_path,
                        syntax_errors=[f"Parser error: {result.stderr}"]
                    )
                
                # Parse JSON result
                parse_result = json.loads(result.stdout)
                
                # Extract tokens from AST
                tokens = self._extract_tokens(parse_result.get('ast', {}))
                
                return ParsedCode(
                    source_code=source_code,
                    ast_data=parse_result.get('ast', {}),
                    tokens=tokens,
                    language="javascript",
                    file_path=file_path,
                    syntax_errors=parse_result.get('syntax_errors', [])
                )
                
            except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
                logger.error(f"Parsing failed: {str(e)}")
                return ParsedCode(
                    source_code=source_code,
                    ast_data={},
                    tokens=[],
                    language="javascript",
                    file_path=file_path,
                    syntax_errors=[f"Parsing error: {str(e)}"]
                )
            finally:
                # Clean up temp file
                Path(f.name).unlink(missing_ok=True)
    
    def _extract_tokens(self, ast_node: Dict[str, Any], tokens: Optional[List[str]] = None) -> List[str]:
        """Extract tokens from AST recursively."""
        if tokens is None:
            tokens = []
        
        if not isinstance(ast_node, dict):
            return tokens
        
        # Add node type as token
        if 'type' in ast_node:
            tokens.append(ast_node['type'])
        
        # Add identifier names, literals, operators
        if ast_node.get('type') == 'Identifier' and 'name' in ast_node:
            tokens.append(ast_node['name'])
        elif ast_node.get('type') == 'Literal' and 'value' in ast_node:
            tokens.append(str(ast_node['value']))
        elif ast_node.get('type') == 'BinaryExpression' and 'operator' in ast_node:
            tokens.append(ast_node['operator'])
        elif ast_node.get('type') == 'UnaryExpression' and 'operator' in ast_node:
            tokens.append(ast_node['operator'])
        elif ast_node.get('type') == 'AssignmentExpression' and 'operator' in ast_node:
            tokens.append(ast_node['operator'])
        elif ast_node.get('type') == 'UpdateExpression' and 'operator' in ast_node:
            tokens.append(ast_node['operator'])
        
        # Recursively process child nodes
        for key, value in ast_node.items():
            if key in ['type', 'loc', 'range', 'start', 'end']:
                continue
            
            if isinstance(value, dict):
                self._extract_tokens(value, tokens)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        self._extract_tokens(item, tokens)
        
        return tokens


class TypeScriptParser:
    """Parser for TypeScript code using TypeScript compiler API."""
    
    def __init__(self):
        """Initialize TypeScript parser."""
        self.node_script = self._create_typescript_parser_script()
        self._validate_typescript_environment()
    
    def _validate_typescript_environment(self):
        """Validate that TypeScript environment is available."""
        try:
            # Check if TypeScript is available
            result = subprocess.run(
                ["node", "-e", "require('typescript'); console.log('TypeScript available');"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                logger.warning("TypeScript not available, falling back to JavaScript parser")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("Node.js or TypeScript not available")
    
    def _create_typescript_parser_script(self) -> str:
        """Create Node.js script for parsing TypeScript."""
        script = """
const fs = require('fs');

try {
    const ts = require('typescript');
    
    const inputFile = process.argv[2];
    const code = fs.readFileSync(inputFile, 'utf8');
    
    // Parse TypeScript code
    const sourceFile = ts.createSourceFile(
        inputFile || 'temp.ts',
        code,
        ts.ScriptTarget.Latest,
        true
    );
    
    // Extract type information
    const program = ts.createProgram([inputFile || 'temp.ts'], {
        allowJs: true,
        checkJs: false,
        noResolve: true
    }, {
        getSourceFile: (fileName) => fileName === (inputFile || 'temp.ts') ? sourceFile : undefined,
        writeFile: () => {},
        getCurrentDirectory: () => process.cwd(),
        getDirectories: () => [],
        fileExists: () => true,
        readFile: () => '',
        getCanonicalFileName: (fileName) => fileName,
        useCaseSensitiveFileNames: () => true,
        getNewLine: () => '\\n'
    });
    
    const typeChecker = program.getTypeChecker();
    
    // Convert AST to JSON-serializable format
    function astToJson(node) {
        const result = {
            kind: ts.SyntaxKind[node.kind],
            kindNumber: node.kind,
            pos: node.pos,
            end: node.end,
            flags: node.flags
        };
        
        // Add text for identifiers and literals
        if (ts.isIdentifier(node)) {
            result.text = node.text;
        } else if (ts.isLiteralExpression(node)) {
            result.text = node.text;
        } else if (ts.isStringLiteral(node)) {
            result.text = node.text;
        }
        
        // Add type information if available
        try {
            const type = typeChecker.getTypeAtLocation(node);
            if (type) {
                result.type = {
                    flags: type.flags,
                    symbol: type.symbol ? type.symbol.name : undefined
                };
            }
        } catch (e) {
            // Type checking might fail, that's okay
        }
        
        // Process children
        result.children = [];
        ts.forEachChild(node, child => {
            result.children.push(astToJson(child));
        });
        
        return result;
    }
    
    const ast = astToJson(sourceFile);
    
    // Extract diagnostics (errors)
    const diagnostics = [
        ...program.getSemanticDiagnostics(sourceFile),
        ...program.getSyntacticDiagnostics(sourceFile)
    ];
    
    const errors = diagnostics.map(diagnostic => {
        const start = sourceFile.getLineAndCharacterOfPosition(diagnostic.start);
        return {
            message: ts.flattenDiagnosticMessageText(diagnostic.messageText, '\\n'),
            line: start.line + 1,
            column: start.character + 1,
            category: ts.DiagnosticCategory[diagnostic.category]
        };
    });
    
    const result = {
        ast: ast,
        parser_type: 'typescript',
        source_length: code.length,
        line_count: code.split('\\n').length,
        syntax_errors: errors,
        has_type_info: true
    };
    
    console.log(JSON.stringify(result));
    
} catch (error) {
    const result = {
        ast: null,
        parser_type: 'typescript',
        syntax_errors: [{
            message: error.message,
            line: null,
            column: null
        }],
        error: error.message,
        has_type_info: false
    };
    
    console.log(JSON.stringify(result));
}
"""
        return script
    
    def parse(self, source_code: str, file_path: Optional[str] = None) -> ParsedCode:
        """
        Parse TypeScript source code.
        
        Args:
            source_code: TypeScript source code to parse
            file_path: Optional path to source file
            
        Returns:
            ParsedCode object with parsing results
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.ts', delete=False) as f:
            f.write(source_code)
            f.flush()
            
            try:
                # Run Node.js TypeScript parser
                result = subprocess.run(
                    ["node", "-e", self.node_script, f.name],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode != 0:
                    logger.error(f"TypeScript parser failed: {result.stderr}")
                    # Fall back to JavaScript parser
                    js_parser = JavaScriptParser(parser_type="babel")
                    parsed = js_parser.parse(source_code, file_path)
                    parsed.language = "typescript"
                    return parsed
                
                # Parse JSON result
                parse_result = json.loads(result.stdout)
                
                # Extract tokens from AST
                tokens = self._extract_typescript_tokens(parse_result.get('ast', {}))
                
                return ParsedCode(
                    source_code=source_code,
                    ast_data=parse_result.get('ast', {}),
                    tokens=tokens,
                    language="typescript",
                    file_path=file_path,
                    syntax_errors=parse_result.get('syntax_errors', []),
                    type_info=self._extract_type_info(parse_result.get('ast', {}))
                )
                
            except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
                logger.error(f"TypeScript parsing failed: {str(e)}")
                # Fall back to JavaScript parser
                js_parser = JavaScriptParser(parser_type="babel")
                parsed = js_parser.parse(source_code, file_path)
                parsed.language = "typescript"
                return parsed
            finally:
                # Clean up temp file
                Path(f.name).unlink(missing_ok=True)
    
    def _extract_typescript_tokens(self, ast_node: Dict[str, Any], tokens: Optional[List[str]] = None) -> List[str]:
        """Extract tokens from TypeScript AST."""
        if tokens is None:
            tokens = []
        
        if not isinstance(ast_node, dict):
            return tokens
        
        # Add node kind as token
        if 'kind' in ast_node:
            tokens.append(ast_node['kind'])
        
        # Add text content
        if 'text' in ast_node:
            tokens.append(ast_node['text'])
        
        # Add type information
        if 'type' in ast_node and isinstance(ast_node['type'], dict):
            if 'symbol' in ast_node['type'] and ast_node['type']['symbol']:
                tokens.append(f"type_{ast_node['type']['symbol']}")
        
        # Process children
        children = ast_node.get('children', [])
        for child in children:
            if isinstance(child, dict):
                self._extract_typescript_tokens(child, tokens)
        
        return tokens
    
    def _extract_type_info(self, ast_node: Dict[str, Any]) -> Dict[str, Any]:
        """Extract type information from TypeScript AST."""
        type_info = {
            'interfaces': [],
            'classes': [],
            'functions': [],
            'variables': [],
            'types': []
        }
        
        def extract_recursive(node):
            if not isinstance(node, dict):
                return
            
            kind = node.get('kind')
            
            if kind == 'InterfaceDeclaration':
                type_info['interfaces'].append({
                    'name': node.get('text', 'anonymous'),
                    'pos': node.get('pos'),
                    'end': node.get('end')
                })
            elif kind == 'ClassDeclaration':
                type_info['classes'].append({
                    'name': node.get('text', 'anonymous'),
                    'pos': node.get('pos'),
                    'end': node.get('end')
                })
            elif kind in ['FunctionDeclaration', 'MethodDeclaration']:
                type_info['functions'].append({
                    'name': node.get('text', 'anonymous'),
                    'pos': node.get('pos'),
                    'end': node.get('end')
                })
            elif kind == 'VariableDeclaration':
                type_info['variables'].append({
                    'name': node.get('text', 'anonymous'),
                    'pos': node.get('pos'),
                    'end': node.get('end')
                })
            elif kind == 'TypeAliasDeclaration':
                type_info['types'].append({
                    'name': node.get('text', 'anonymous'),
                    'pos': node.get('pos'),
                    'end': node.get('end')
                })
            
            # Process children
            for child in node.get('children', []):
                extract_recursive(child)
        
        extract_recursive(ast_node)
        return type_info


class CodeParser:
    """Unified parser for JavaScript and TypeScript code."""
    
    def __init__(self):
        """Initialize unified code parser."""
        self.js_parser = JavaScriptParser()
        self.ts_parser = TypeScriptParser()
    
    def parse(self, source_code: str, file_path: Optional[str] = None, language: Optional[str] = None) -> ParsedCode:
        """
        Parse source code with automatic language detection.
        
        Args:
            source_code: Source code to parse
            file_path: Optional path to source file
            language: Optional language hint ('javascript' or 'typescript')
            
        Returns:
            ParsedCode object with parsing results
        """
        # Detect language if not specified
        if language is None:
            language = self._detect_language(source_code, file_path)
        
        # Use appropriate parser
        if language == 'typescript':
            return self.ts_parser.parse(source_code, file_path)
        else:
            return self.js_parser.parse(source_code, file_path)
    
    def _detect_language(self, source_code: str, file_path: Optional[str] = None) -> str:
        """Detect programming language from code and file path."""
        # Check file extension first
        if file_path:
            path = Path(file_path)
            if path.suffix in ['.ts', '.tsx']:
                return 'typescript'
            elif path.suffix in ['.js', '.jsx']:
                return 'javascript'
        
        # Check for TypeScript-specific syntax
        typescript_indicators = [
            'interface ', 'type ', 'declare ', 'namespace ',
            ': string', ': number', ': boolean', ': any',
            '<T>', '<T extends', 'public ', 'private ', 'protected ',
            'readonly ', 'implements ', 'enum '
        ]
        
        for indicator in typescript_indicators:
            if indicator in source_code:
                return 'typescript'
        
        return 'javascript'


class MutationDataset(Dataset):
    """Dataset for mutation testing training data."""
    
    def __init__(
        self,
        data_files: List[str],
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        parser: Optional[CodeParser] = None
    ):
        """
        Initialize mutation dataset.
        
        Args:
            data_files: List of data file paths
            tokenizer: Tokenizer for encoding text
            max_length: Maximum sequence length
            parser: Code parser instance
        """
        self.data_files = data_files
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.parser = parser or CodeParser()
        
        self.examples = []
        self._load_data()
    
    @classmethod
    def from_directory(cls, data_dir: str, tokenizer: Optional[AutoTokenizer] = None):
        """
        Create dataset from directory structure.
        
        Args:
            data_dir: Directory containing training data
            tokenizer: Optional tokenizer (will use default if None)
            
        Returns:
            Dataset object with pretraining_data, supervised_data, and rl_data attributes
        """
        from transformers import AutoTokenizer
        
        data_path = Path(data_dir)
        
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        
        # Load pretraining data (JavaScript files)
        pretraining_files = []
        pretraining_dir = data_path / "pretraining"
        if pretraining_dir.exists():
            pretraining_files = list(pretraining_dir.glob("*.js")) + list(pretraining_dir.glob("*.ts"))
            pretraining_files = [str(f) for f in pretraining_files]
        
        # Load supervised data (mutation pairs)
        supervised_files = []
        supervised_dir = data_path / "supervised"
        if supervised_dir.exists():
            supervised_files = list(supervised_dir.glob("*.json")) + list(supervised_dir.glob("*.jsonl"))
            supervised_files = [str(f) for f in supervised_files]
        
        # Load RL data (feedback data)
        rl_files = []
        rl_dir = data_path / "reinforcement"
        if rl_dir.exists():
            rl_files = list(rl_dir.glob("*.json")) + list(rl_dir.glob("*.jsonl"))
            rl_files = [str(f) for f in rl_files]
        
        # Create a container object with the different data splits
        class DatasetContainer:
            def __init__(self):
                self.pretraining_data = cls(pretraining_files, tokenizer) if pretraining_files else None
                self.supervised_data = cls(supervised_files, tokenizer) if supervised_files else None
                self.rl_data = cls(rl_files, tokenizer) if rl_files else None
                self.validation_data = self.supervised_data  # Use supervised data for validation
        
        return DatasetContainer()
    
    def _load_data(self):
        """Load and process data files."""
        for file_path in self.data_files:
            try:
                if file_path.endswith('.json'):
                    self._load_json_file(file_path)
                elif file_path.endswith('.jsonl'):
                    self._load_jsonl_file(file_path)
                else:
                    self._load_source_file(file_path)
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {str(e)}")
    
    def _load_json_file(self, file_path: str):
        """Load JSON data file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            for item in data:
                self._process_data_item(item)
        else:
            self._process_data_item(data)
    
    def _load_jsonl_file(self, file_path: str):
        """Load JSONL data file."""
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    self._process_data_item(item)
    
    def _load_source_file(self, file_path: str):
        """Load source code file."""
        with open(file_path, 'r') as f:
            source_code = f.read()
        
        # Parse the source code
        parsed = self.parser.parse(source_code, file_path)
        
        # Create training example
        self.examples.append({
            'source_code': source_code,
            'file_path': file_path,
            'language': parsed.language,
            'ast_data': parsed.ast_data,
            'tokens': parsed.tokens
        })
    
    def _process_data_item(self, item: Dict[str, Any]):
        """Process a single data item."""
        
        # Handle mutation pair data (original_code + mutated_code)
        if 'original_code' in item and 'mutated_code' in item:
            # Parse original code if not already parsed
            if 'original_ast' not in item or item['original_ast'] is None:
                original_parsed = self.parser.parse(item['original_code'], item.get('file_path'))
                item['original_ast'] = original_parsed.ast_data
                item['original_tokens'] = original_parsed.tokens
                item['language'] = original_parsed.language
            
            # Parse mutated code if not already parsed
            if 'mutated_ast' not in item or item['mutated_ast'] is None:
                mutated_parsed = self.parser.parse(item['mutated_code'], item.get('file_path'))
                item['mutated_ast'] = mutated_parsed.ast_data
                item['mutated_tokens'] = mutated_parsed.tokens
            
            # Store as source_code for compatibility (use original code)
            item['source_code'] = item['original_code']
            item['ast_data'] = item['original_ast']
            item['tokens'] = item['original_tokens']
            
            self.examples.append(item)
            
        # Handle single source code data
        elif 'source_code' in item:
            # Parse if not already parsed
            if 'ast_data' not in item:
                parsed = self.parser.parse(item['source_code'], item.get('file_path'))
                item['ast_data'] = parsed.ast_data
                item['tokens'] = parsed.tokens
                item['language'] = parsed.language
            
            self.examples.append(item)
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single example."""
        example = self.examples[idx]
        
        # Tokenize source code
        source_encoding = self.tokenizer(
            example['source_code'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Create AST token sequence
        ast_tokens = ' '.join(example.get('tokens', []))
        ast_encoding = self.tokenizer(
            ast_tokens,
            max_length=self.max_length // 2,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'source_input_ids': source_encoding['input_ids'].squeeze(),
            'source_attention_mask': source_encoding['attention_mask'].squeeze(),
            'ast_input_ids': ast_encoding['input_ids'].squeeze(),
            'ast_attention_mask': ast_encoding['attention_mask'].squeeze(),
            'language': example.get('language', 'javascript'),
            'file_path': example.get('file_path', '')
        }


def create_mutation_dataloader(
    data_files: List[str],
    tokenizer: AutoTokenizer,
    batch_size: int = 8,
    max_length: int = 512,
    shuffle: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """
    Create a DataLoader for mutation testing data.
    
    Args:
        data_files: List of data file paths
        tokenizer: Tokenizer for encoding
        batch_size: Batch size
        max_length: Maximum sequence length
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader instance
    """
    dataset = MutationDataset(
        data_files=data_files,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


def validate_parsers() -> Dict[str, bool]:
    """
    Validate that all required parsers are available.
    
    Returns:
        Dictionary with parser availability status
    """
    status = {
        'node_js': False,
        'javascript_parser': False,
        'typescript_parser': False
    }
    
    # Check Node.js
    try:
        result = subprocess.run(
            ["node", "--version"],
            capture_output=True,
            text=True,
            timeout=10
        )
        status['node_js'] = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    # Check JavaScript parsers
    try:
        js_parser = JavaScriptParser()
        test_code = "function test() { return 42; }"
        parsed = js_parser.parse(test_code)
        status['javascript_parser'] = len(parsed.syntax_errors) == 0
    except Exception:
        pass
    
    # Check TypeScript parser
    try:
        ts_parser = TypeScriptParser()
        test_code = "function test(): number { return 42; }"
        parsed = ts_parser.parse(test_code)
        status['typescript_parser'] = len(parsed.syntax_errors) == 0
    except Exception:
        pass
    
    return status
