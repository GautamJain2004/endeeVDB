# Example Queries and Expected Results

This document contains example queries that demonstrate the semantic search capabilities of the Endee AI system. These queries showcase how the system finds relevant documents based on meaning rather than exact keyword matches.

## Query 1: Understanding Neural Network Training

**Query**: "How do neural networks learn and improve their accuracy?"

**Expected Results**:
1. **18_gradient_descent.txt** - Explains the optimization algorithm used to train neural networks
2. **19_backpropagation.txt** - Describes how gradients are computed and propagated through networks
3. **15_model_evaluation.txt** - Covers how to measure and improve model accuracy
4. **10_supervised_learning.txt** - Discusses the learning process with labeled data
5. **01_machine_learning_intro.txt** - Provides foundational concepts about learning from data

**Semantic Match Explanation**: This query doesn't use exact terms like "gradient descent" or "backpropagation," but the semantic search understands the query is about the training process and returns documents explaining optimization, learning algorithms, and evaluation methods.

---

## Query 2: Processing Text with AI

**Query**: "What techniques help computers understand human language?"

**Expected Results**:
1. **04_natural_language_processing.txt** - Core NLP concepts and techniques
2. **08_transformer_architecture.txt** - Modern architecture for language understanding
3. **33_word_embeddings.txt** - How words are represented for machine processing
4. **09_attention_mechanism.txt** - Key mechanism for understanding context
5. **36_machine_translation.txt** - Application of language understanding

**Semantic Match Explanation**: The query uses conversational language ("help computers understand human language") rather than technical terms like "NLP" or "transformers." The system semantically understands this refers to natural language processing and returns relevant documents.

---

## Query 3: Preventing Model Overfitting

**Query**: "My model memorizes training data instead of generalizing"

**Expected Results**:
1. **16_overfitting_underfitting.txt** - Directly addresses overfitting problems
2. **17_regularization_techniques.txt** - Techniques to prevent overfitting
3. **48_cross_validation.txt** - Validation strategies to detect overfitting
4. **15_model_evaluation.txt** - Evaluation methods to identify generalization issues
5. **22_batch_normalization.txt** - Normalization technique that helps with generalization

**Semantic Match Explanation**: This query describes a problem symptom ("memorizes training data") without using the technical term "overfitting." The semantic search understands the concept and returns documents about overfitting, regularization, and validation techniques.

---

## Query 4: Image Recognition Systems

**Query**: "Building systems that can identify objects in photos"

**Expected Results**:
1. **40_object_detection.txt** - Directly about identifying objects in images
2. **43_image_classification.txt** - Classifying images into categories
3. **05_computer_vision.txt** - Broad overview of visual understanding
4. **06_convolutional_neural_networks.txt** - Architecture commonly used for image tasks
5. **42_facial_recognition.txt** - Specific application of object identification

**Semantic Match Explanation**: The query uses plain language ("identify objects in photos") instead of technical terms like "object detection" or "computer vision." The system understands the semantic meaning and returns relevant computer vision documents.

---

## Query 5: Attention Mechanisms in Modern AI

**Query**: "attention mechanism transformer"

**Expected Results**:
1. **09_attention_mechanism.txt** - Dedicated document on attention mechanisms
2. **08_transformer_architecture.txt** - Architecture that uses attention as primary component
3. **04_natural_language_processing.txt** - Field where attention mechanisms are widely used
4. **33_word_embeddings.txt** - Related to how transformers process text
5. **36_machine_translation.txt** - Application that benefits from attention

**Semantic Match Explanation**: This keyword-style query demonstrates that semantic search also works well with technical terms, finding documents that discuss attention mechanisms and their applications in transformer architectures.

---

## Query 6: Learning Without Labels

**Query**: "discovering patterns in data without human annotations"

**Expected Results**:
1. **11_unsupervised_learning.txt** - Learning from unlabeled data
2. **29_clustering_algorithms.txt** - Finding patterns through grouping
3. **30_dimensionality_reduction.txt** - Discovering structure in high-dimensional data
4. **31_autoencoders.txt** - Neural networks that learn representations without labels
5. **45_anomaly_detection.txt** - Finding unusual patterns without labeled examples

**Semantic Match Explanation**: The query describes unsupervised learning without using that term. It uses phrases like "without human annotations" and "discovering patterns," which the semantic search correctly maps to unsupervised learning techniques.

---

## Query 7: Improving Model Performance

**Query**: "techniques to make machine learning models work better"

**Expected Results**:
1. **47_hyperparameter_tuning.txt** - Optimizing model configuration
2. **14_feature_engineering.txt** - Creating better input features
3. **17_regularization_techniques.txt** - Preventing overfitting for better performance
4. **25_ensemble_methods.txt** - Combining models for improved results
5. **21_data_augmentation.txt** - Expanding training data for better learning

**Semantic Match Explanation**: This very general query ("work better") demonstrates semantic understanding by returning documents about various performance improvement techniques rather than just documents containing the word "better."

---

## Query 8: Environmental Science Query

**Query**: "global warming greenhouse gases fossil fuels"

**Expected Results**:
1. **51_climate_change_overview.txt** - Discusses greenhouse gases, fossil fuels, and climate change
2. (Other results would be AI/ML documents with lower similarity scores)

**Semantic Match Explanation**: This query demonstrates cross-domain search. The system correctly identifies the climate change document as most relevant, even though most of the corpus is about AI/ML. This shows the semantic search can distinguish between different domains.

---

## Query 9: Sequence Processing

**Query**: "handling sequential data like time series or text"

**Expected Results**:
1. **07_recurrent_neural_networks.txt** - Architecture designed for sequential data
2. **44_time_series_forecasting.txt** - Specific application to temporal sequences
3. **08_transformer_architecture.txt** - Modern approach to sequence processing
4. **04_natural_language_processing.txt** - Processing text sequences
5. **09_attention_mechanism.txt** - Mechanism for handling sequence relationships

**Semantic Match Explanation**: The query mentions "sequential data" and gives examples ("time series or text") without naming specific architectures. The semantic search understands this refers to sequence modeling and returns documents about RNNs, transformers, and sequence applications.

---

## Query 10: Deploying AI Models

**Query**: "putting trained models into production environments"

**Expected Results**:
1. **49_model_deployment.txt** - Directly about deploying models
2. **50_mlops_practices.txt** - Operational practices for production ML
3. **15_model_evaluation.txt** - Evaluation before deployment
4. **48_cross_validation.txt** - Validation techniques for production readiness
5. **47_hyperparameter_tuning.txt** - Optimization before deployment

**Semantic Match Explanation**: The query uses business language ("putting into production") rather than technical terms like "deployment" or "MLOps." The semantic search understands the concept and returns relevant documents about deployment and operational practices.

---

## Testing These Queries

To test these queries with the system:

```bash
# Load the sample dataset first
python main.py demo --load-samples

# Then run each query
python main.py search "How do neural networks learn and improve their accuracy?" --k 5
python main.py search "What techniques help computers understand human language?" --k 5
python main.py search "My model memorizes training data instead of generalizing" --k 5
python main.py search "Building systems that can identify objects in photos" --k 5
python main.py search "attention mechanism transformer" --k 5
python main.py search "discovering patterns in data without human annotations" --k 5
python main.py search "techniques to make machine learning models work better" --k 5
python main.py search "global warming greenhouse gases fossil fuels" --k 5
python main.py search "handling sequential data like time series or text" --k 5
python main.py search "putting trained models into production environments" --k 5
```

## Key Semantic Search Capabilities Demonstrated

1. **Natural Language Understanding**: Queries use conversational language, not just keywords
2. **Concept Mapping**: System maps informal descriptions to technical concepts
3. **Synonym Recognition**: Different ways of expressing the same idea are understood
4. **Context Awareness**: Multi-word queries are understood as complete concepts
5. **Cross-Domain Search**: Can distinguish between different topic domains
6. **Problem-to-Solution Mapping**: Queries describing problems find solution documents
7. **Generalization**: Broad queries return relevant specific documents
8. **Technical Term Recognition**: Also works well with precise technical terminology
9. **Multi-Concept Queries**: Handles queries with multiple related concepts
10. **Semantic Ranking**: Results are ranked by meaning similarity, not keyword frequency

## Notes on Expected Results

- The exact ranking may vary slightly depending on the embedding model and similarity scores
- All listed expected results should appear in the top 5-10 results
- Similarity scores typically range from 0.3 to 0.8 for relevant documents
- Documents not listed may also appear with lower similarity scores
- The system demonstrates semantic understanding by finding relevant documents even when query terms don't appear in the document text
