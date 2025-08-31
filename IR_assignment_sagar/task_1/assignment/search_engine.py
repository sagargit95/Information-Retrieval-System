import pandas as pd
import re
from collections import defaultdict
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import config  # Import from the config file (remove if not needed)

DATA_DIR = "data"
PUBLICATIONS_FILE = os.path.join(DATA_DIR, "publications.csv")
INDEX_FILE = os.path.join(DATA_DIR, "search_index.pkl")
TFIDF_VECTORIZER_FILE = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
TFIDF_MATRIX_FILE = os.path.join(DATA_DIR, "tfidf_matrix.pkl")

class SearchEngine:
    def __init__(self):
        self.publications_df = None
        self.inverted_index = defaultdict(list)
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.load_data()

    def preprocess_text(self, text):
        """Basic text preprocessing: lowercase, remove punctuation, tokenize."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove non-alphanumeric
        return text

    def build_inverted_index(self):
        """Build an inverted index from the title and authors columns."""
        self.inverted_index = defaultdict(list)
        if self.publications_df is None or self.publications_df.empty:
            print("Warning: No data available to build inverted index.")
            return
        for idx, row in self.publications_df.iterrows():
            # Convert title and authors to strings, replacing NaN with empty string
            title = str(row['title']) if pd.notna(row['title']) else ""
            authors = str(row['authors']) if pd.notna(row['authors']) else ""
            text_to_index = self.preprocess_text(title + " " + authors)
            
            # Process each term in the text
            for term in text_to_index.split():
                self.inverted_index[term].append(idx)
        
        # Save inverted index
        with open(INDEX_FILE, 'wb') as f:
            pickle.dump(self.inverted_index, f)
        print("Inverted index built and saved.")

    def build_tfidf_model(self):
        """Builds a TF-IDF model for ranking."""
        print("Building TF-IDF model...")
        if self.publications_df is None or self.publications_df.empty:
            print("Warning: No data available to build TF-IDF model.")
            return

        # Combine title and authors for TF-IDF, handling NaN
        corpus = [
            self.preprocess_text(
                (str(row['title']) if pd.notna(row['title']) else "") + " " +
                (str(row['authors']) if pd.notna(row['authors']) else "")
            )
            for index, row in self.publications_df.iterrows()
        ]
        
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
        
        # Save TF-IDF components
        with open(TFIDF_VECTORIZER_FILE, 'wb') as f:
            pickle.dump(self.tfidf_vectorizer, f)
        with open(TFIDF_MATRIX_FILE, 'wb') as f:
            pickle.dump(self.tfidf_matrix, f)
        print("TF-IDF model built and saved.")

    def load_data(self):
        """Loads publications data and existing index/TF-IDF if available."""
        if not os.path.exists(PUBLICATIONS_FILE):
            print("Publications data not found. Please run crawler.py first.")
            self.publications_df = pd.DataFrame()
            return

        try:
            self.publications_df = pd.read_csv(PUBLICATIONS_FILE)
            print(f"Loaded {len(self.publications_df)} publications.")
        except Exception as e:
            print(f"Error loading publications data: {e}")
            self.publications_df = pd.DataFrame()
            return
        
        # Load inverted index
        if os.path.exists(INDEX_FILE):
            print("Loading inverted index...")
            with open(INDEX_FILE, 'rb') as f:
                self.inverted_index = pickle.load(f)
            print("Inverted index loaded.")
        else:
            self.build_inverted_index()
            
        # Load TF-IDF components
        if os.path.exists(TFIDF_VECTORIZER_FILE) and os.path.exists(TFIDF_MATRIX_FILE):
            print("Loading TF-IDF model...")
            with open(TFIDF_VECTORIZER_FILE, 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            with open(TFIDF_MATRIX_FILE, 'rb') as f:
                self.tfidf_matrix = pickle.load(f)
            print("TF-IDF model loaded.")
        else:
            self.build_tfidf_model()

    def search(self, query):
        """Performs a search and ranks results by TF-IDF cosine similarity."""
        preprocessed_query = self.preprocess_text(query)
        query_words = preprocessed_query.split()
        
        if not query_words:
            return []

        # Find documents that contain at least one query word using the inverted index
        candidate_doc_ids = set()
        for word in query_words:
            if word in self.inverted_index:
                candidate_doc_ids.update(self.inverted_index[word])
        
        if not candidate_doc_ids:
            return []
            
        # Filter publications dataframe to only include candidate documents
        candidate_df = self.publications_df.loc[list(candidate_doc_ids)].copy()

        if self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            print("TF-IDF model not loaded. Returning unranked results.")
            return [
                {
                    'title': row['title'] if pd.notna(row['title']) else "Unknown Title",
                    'authors': row['authors'] if pd.notna(row['authors']) else "Unknown Authors",
                    'publication_year': row.get('publication_year', 'N/A'),
                    'publication_url': row.get('publication_url', ''),
                    'author_profile_urls': row.get('author_profile_urls', ''),
                    'score': 1.0
                }
                for _, row in candidate_df.iterrows()
            ]

        # Transform the query into a TF-IDF vector
        query_vector = self.tfidf_vectorizer.transform([preprocessed_query])
        
        # Get TF-IDF vectors for candidate documents
        candidate_indices = [idx for idx in candidate_doc_ids if idx in self.publications_df.index]
        candidate_tfidf_matrix = self.tfidf_matrix[candidate_indices]
        
        # Calculate cosine similarity
        cosine_similarities = linear_kernel(query_vector, candidate_tfidf_matrix).flatten()
        
        # Combine similarities with candidate documents and sort
        results = []
        for i, doc_id in enumerate(candidate_indices):
            doc = self.publications_df.loc[doc_id].to_dict()
            doc['score'] = cosine_similarities[i]
            results.append({
                'title': doc['title'] if pd.notna(doc['title']) else "Unknown Title",
                'authors': doc['authors'] if pd.notna(doc['authors']) else "Unknown Authors",
                'publication_year': doc.get('publication_year', 'N/A'),
                'publication_url': doc.get('publication_url', ''),
                'author_profile_urls': doc.get('author_profile_urls', ''),
                'score': doc['score']
            })

        # Sort results by score in descending order
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results

    def update_index(self):
        """Reloads data and rebuilds index/TF-IDF. To be called after crawler runs."""
        print("Updating search engine index...")
        self.load_data()  # This will trigger rebuild if files are new/missing
        print("Index update complete.")

if __name__ == "__main__":
    # Example Usage:
    engine = SearchEngine()
    
    # Simulate an update (e.g., after the crawler runs)
    # engine.update_index()

    while True:
        query = input("Enter your query (or 'quit' to exit): ")
        if query.lower() == 'quit':
            break
        
        results = engine.search(query)
        
        if results:
            print(f"\nFound {len(results)} results for '{query}':")
            for i, res in enumerate(results[:10]):  # Display top 10
                print(f"--- Result {i+1} (Score: {res['score']:.4f}) ---")
                print(f"Title: {res['title']}")
                print(f"Authors: {res['authors']}")
                print(f"Year: {res['publication_year']}")
                print(f"Publication URL: {res['publication_url']}")
                if 'author_profile_urls' in res and res['author_profile_urls']:
                    profiles = res['author_profile_urls'].split('; ')
                    print("Author Profiles:")
                    for profile in profiles:
                        print(f"  - {profile}")
                print("-" * 30)
        else:
            print(f"No results found for '{query}'.")