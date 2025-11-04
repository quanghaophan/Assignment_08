"""
Building a Semantic Search Engine with Text Embeddings for Clothing Products

This script demonstrates how to build a semantic search engine using Azure OpenAI's
text-embedding-3-small model to find similar clothing products based on descriptions.

Author: haopq1
Date: November 2025
"""

import os
from openai import AzureOpenAI
from scipy.spatial.distance import cosine
import time

# Step 1: Setup AzureOpenAI - Configure your Azure OpenAI credentials
# Note: You need to set these environment variables with your actual Azure OpenAI credentials
os.environ["AZURE_OPENAI_ENDPOINT"] = ""
os.environ["AZURE_OPENAI_API_KEY"] = ""
os.environ["AZURE_DEPLOYMENT_NAME"] = "text-embedding-3-small"

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_version="2024-07-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

# Step 2: Sample product data - Extended dataset for better testing
products = [
    {
        "title": "Classic Blue Jeans",
        "short_description": "Comfortable blue denim jeans with a relaxed fit.",
        "price": 49.99,
        "category": "Jeans"
    },
    {
        "title": "Red Hoodie",
        "short_description": "Cozy red hoodie made from organic cotton.",
        "price": 39.99,
        "category": "Hoodies"
    },
    {
        "title": "Black Leather Jacket",
        "short_description": "Stylish black leather jacket with a slim fit design.",
        "price": 120.00,
        "category": "Jackets"
    },
    {
        "title": "White Cotton T-Shirt",
        "short_description": "Soft white cotton t-shirt perfect for everyday wear.",
        "price": 19.99,
        "category": "T-Shirts"
    },
    {
        "title": "Navy Blue Chinos",
        "short_description": "Casual navy blue chino pants with a modern fit.",
        "price": 45.00,
        "category": "Pants"
    },
    {
        "title": "Gray Wool Sweater",
        "short_description": "Warm gray wool sweater ideal for cold weather.",
        "price": 65.00,
        "category": "Sweaters"
    },
    {
        "title": "Black Running Shoes",
        "short_description": "Lightweight black running shoes with excellent cushioning.",
        "price": 89.99,
        "category": "Shoes"
    },
    {
        "title": "Green Cargo Shorts",
        "short_description": "Durable green cargo shorts with multiple pockets.",
        "price": 35.00,
        "category": "Shorts"
    },
    {
        "title": "Pink Cotton Sweatshirt",
        "short_description": "Comfortable pink cotton sweatshirt with a cozy feel.",
        "price": 42.99,
        "category": "Sweatshirts"
    },
    {
        "title": "Brown Leather Boots",
        "short_description": "Sturdy brown leather boots perfect for outdoor activities.",
        "price": 125.00,
        "category": "Boots"
    },
    {
        "title": "Striped Long Sleeve Shirt",
        "short_description": "Classic striped long sleeve shirt made from breathable fabric.",
        "price": 29.99,
        "category": "Shirts"
    },
    {
        "title": "Denim Jacket",
        "short_description": "Vintage-style denim jacket with a comfortable fit.",
        "price": 55.00,
        "category": "Jackets"
    }
]

# Step 3: Function to get embeddings from Azure OpenAI
def get_embedding(text, max_retries=3, delay=1):
    """
    Generate text embedding using Azure OpenAI's text-embedding-3-small model.
    
    Args:
        text (str): Input text to generate embedding for
        max_retries (int): Maximum number of retry attempts
        delay (int): Delay between retry attempts in seconds
    
    Returns:
        list: Vector embedding of the input text
    """
    for attempt in range(max_retries):
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            embedding = response.data[0].embedding
            return embedding
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                print("Max retries reached. Unable to get embedding.")
                return None

# Step 4: Generate embeddings for all product descriptions
print("Generating embeddings for product descriptions...")
print("=" * 50)

for i, product in enumerate(products):
    print(f"Processing product {i+1}/{len(products)}: {product['title']}")
    embedding = get_embedding(product["short_description"])
    if embedding:
        product["embedding"] = embedding
    else:
        print(f"Failed to generate embedding for: {product['title']}")

print("\nEmbedding generation completed!")
print("=" * 50)

# Step 5: Define search queries (using dummy input as requested)
search_queries = [
    "warm cotton sweatshirt",
    "comfortable running shoes",
    "leather jacket for winter",
    "casual denim pants",
    "cozy wool sweater"
]

# Step 6: Function to compute similarity score
def similarity_score(vec1, vec2):
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec1 (list): First vector
        vec2 (list): Second vector
    
    Returns:
        float: Similarity score (1 - cosine_distance)
    """
    return 1 - cosine(vec1, vec2)  # cosine returns distance; 1 - distance = similarity

# Step 7: Function to perform semantic search
def semantic_search(query, products, top_n=3):
    """
    Perform semantic search to find most similar products.
    
    Args:
        query (str): Search query
        products (list): List of product dictionaries with embeddings
        top_n (int): Number of top results to return
    
    Returns:
        list: Sorted list of (similarity_score, product) tuples
    """
    print(f"\nSearching for: '{query}'")
    print("-" * 40)
    
    # Get embedding for the user query
    query_embedding = get_embedding(query)
    
    if not query_embedding:
        print("Failed to generate query embedding.")
        return []
    
    # Compute cosine similarity between query and each product
    scores = []
    for product in products:
        if "embedding" in product:
            score = similarity_score(query_embedding, product["embedding"])
            scores.append((score, product))
    
    # Sort products by similarity descending
    scores.sort(key=lambda x: x[0], reverse=True)
    
    # Display top matches
    print(f"Top {top_n} matching products:\n")
    for i, (score, product) in enumerate(scores[:top_n], 1):
        print(f"{i}. Title: {product['title']}")
        print(f"   Description: {product['short_description']}")
        print(f"   Price: ${product['price']}")
        print(f"   Category: {product['category']}")
        print(f"   Similarity Score: {score:.4f}\n")
    
    return scores[:top_n]

# Step 8: Execute semantic searches for all queries
def main():
    """
    Main function to execute semantic search for multiple queries.
    """
    print("\nSEMANTIC SEARCH ENGINE FOR CLOTHING PRODUCTS")
    print("=" * 60)
    
    # Perform searches for each query
    for query in search_queries:
        results = semantic_search(query, products, top_n=3)
        print("=" * 60)
    
    # Additional analysis: Show product with highest average similarity
    print("\nADDITIONAL ANALYSIS")
    print("=" * 40)
    
    # Calculate average similarity for each product across all queries
    product_avg_scores = {}
    
    for product in products:
        if "embedding" not in product:
            continue
            
        total_score = 0
        for query in search_queries:
            query_embedding = get_embedding(query)
            if query_embedding:
                score = similarity_score(query_embedding, product["embedding"])
                total_score += score
        
        avg_score = total_score / len(search_queries)
        product_avg_scores[product["title"]] = avg_score
    
    # Sort by average score
    sorted_products = sorted(product_avg_scores.items(), key=lambda x: x[1], reverse=True)
    
    print("Products ranked by average similarity across all queries:")
    for i, (title, avg_score) in enumerate(sorted_products[:5], 1):
        print(f"{i}. {title}: {avg_score:.4f}")

if __name__ == "__main__":
    # Note: Before running, make sure to set your actual Azure OpenAI credentials
    # in the environment variables at the top of this script
    
    # Check if embeddings are generated successfully
    products_with_embeddings = [p for p in products if "embedding" in p]
    
    if len(products_with_embeddings) > 0:
        main()
    else:
        print("\nNo embeddings were generated successfully.")
        print("Please check your Azure OpenAI credentials and try again.")
        print("\nTo run this script:")
        print("1. Set your Azure OpenAI endpoint in AZURE_OPENAI_ENDPOINT")
        print("2. Set your Azure OpenAI API key in AZURE_OPENAI_API_KEY")
        print("3. Ensure your deployment name matches 'text-embedding-3-small'")