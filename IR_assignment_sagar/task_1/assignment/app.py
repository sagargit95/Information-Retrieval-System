from flask import Flask, render_template, request
from markupsafe import Markup
import sys
import os

# Add the directory containing search_engine.py to the Python path
# This allows Flask to import it directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from search_engine import SearchEngine
import config # Import the new config file

app = Flask(__name__)
search_engine = SearchEngine() # Initialize your search engine

# Create a templates directory for HTML files
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
if not os.path.exists(TEMPLATES_DIR):
    os.makedirs(TEMPLATES_DIR)

@app.route('/')
def index():
    """Main search page."""
    return render_template('index.html', results=None, query="")

@app.route('/search', methods=['GET'])
def search():
    """Handles search queries and displays results."""
    query = request.args.get('q', '')
    results = []
    if query:
        print(f"Searching for: '{query}'")
        search_results = search_engine.search(query)
        # Prepare results for display, adding clickable links
        results = []
        for res in search_results:
            authors_with_links = []
            if res.get('author_profile_urls'):
                author_names = res['authors'].split(', ')
                profile_urls = res['author_profile_urls'].split('; ')
                
                # Match names to URLs, assuming order is consistent
                for i, name in enumerate(author_names):
                    if i < len(profile_urls):
                        authors_with_links.append(f'<a href="{profile_urls[i]}" target="_blank">{name}</a>')
                    else:
                        authors_with_links.append(name) # Fallback if no URL
            else:
                authors_with_links = [res['authors']]

            results.append({
                'title': res['title'],
                'authors_html': Markup(", ".join(authors_with_links)), # Use Markup to render HTML
                'publication_year': res['publication_year'],
                'publication_url': res['publication_url'],
                'score': res['score']
            })

    return render_template('index.html', results=results, query=query)

if __name__ == '__main__':
    # This block will run when you execute app.py directly
    # In Jupyter, you'll typically run it via Flask directly or with ngrok
    print("Initializing Flask app. Make sure data/ and index files are ready.")
    app.run(debug=True, port=5000)