```mermaid
graph TD
    %% Define styles for classes and data objects
    classDef object fill:#f9f,stroke:#333,stroke-width:2px,color:black;
    classDef data fill:#e1f5fe,stroke:#0277bd,stroke-width:1px,color:black,stroke-dasharray: 5 5;
    classDef storage fill:#ffe0b2,stroke:#f57c00,stroke-width:2px,color:black;
    classDef config fill:#dcedc8,stroke:#689f38,stroke-width:1px,color:black;

    %% Initial Configuration
    subgraph Initialization
        CFG[config.yaml]:::config
    end

    %% Define Class Instances (Processors)
    DH([DataHandler]):::object
    TP([TextProcessor]):::object
    MM([ModelManager]):::object
    DV([DocumentVectorizer]):::object

    %% Connect Config to Instances
    CFG -.->|init params| DH
    CFG -.->|regex patterns| TP
    CFG -.->|w2v params| MM

    %% ================= PHASE 1: Training Path =================
    subgraph "Phase 1: Model Training (Learning Path)"
        direction TB
        TrainURL[Train Data URL]:::data -->|download_data| DH
        DH -->|pd.read_csv| DF_Train[Train DataFrame]:::data
        
        DF_Train -->|prepare_corpus iteration| TP
        TP -- segments & tokenizes --> Corpus[Tokenized Corpus<br/>List of Lists of Str]:::data
        
        Corpus -->|train| MM
        MM -- produces internal state --> W2V{{Trained Word2Vec Model}}:::storage
    end

    %% ================= PHASE 2: Application Path =================
    subgraph "Phase 2: Test Data Vectorization (Application Path)"
        direction TB
        TestURL[Test Data URL]:::data -->|download_data| DH
        DH -->|pd.read_csv| DF_Test[Test DataFrame:::data]
        
        %% The iteration loop over test documents
        subgraph "Per Document Iteration Loop"
            DF_Test -- next row text --> RawDoc[Raw Single Document<br/>Title + Desc:::data]
            RawDoc -->|vectorize_document| DV

            %% Inside DocumentVectorizer
            subgraph "Inside DocumentVectorizer"
                DV -- 1. segment/tokenize text --> TP
                TP -- returns tokens --> DocTokens[Document Tokenized Sentences:::data]
                DocTokens -- 2. get_vector for tokens --> MM
                W2V -.->|provide vector lookup| MM
                MM -- returns numpy arrays --> TokenVecs[Word Vectors:::data]
                TokenVecs -- 3. aggregates means --> DV
            end
            
            DV -- returns final array --> FinalDocVec[Single Document Vector<br/>Numpy Array:::data]
            
            %% ID Generation (happens in main loop alongside vectorization)
            CFG -.->|class_mapping| IDGen[ID Generation Logic<br/>class_idx]
            IDGen --> DocID[Doc ID string:::data]
            
            FinalDocVec --- TupleMerge(Tuple Merge)
            DocID --- TupleMerge
            TupleMerge --> ResultTuple[Tuple: doc_id, vector:::data]
        end

        ResultTuple -->|Append to list| ResultsList[List of Results:::data]
    end

    %% ================= PHASE 3: Saving Output =================
    subgraph "Phase 3: Output Generation"
        ResultsList -->|save_vectors| DH
        DH -- formats TSV --> FinalFile[(Final Output File<br/>assets/vectors/test/vectors.tsv)]:::storage
    end
```