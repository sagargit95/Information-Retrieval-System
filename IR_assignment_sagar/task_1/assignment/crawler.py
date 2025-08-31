import requests
from bs4 import BeautifulSoup
import time
import pandas as pd
import os
from urllib.parse import urljoin, urlparse

# Base URL for the department's publications
BASE_URL = "https://pureportal.coventry.ac.uk"
DEPARTMENT_ORG_ID = "organisations/fbl-school-of-economics-finance-and-accounting"
DEPARTMENT_PUBLICATIONS_URL = f"{BASE_URL}/en/{DEPARTMENT_ORG_ID}/publications/"
DATA_DIR = "data"
PUBLICATIONS_FILE = os.path.join(DATA_DIR, "publications.csv")

# Create data directory if it doesn't exist
os.makedirs(DATA_DIR, exist_ok=True)

# Robots.txt adherence (basic implementation)
# In a real-world scenario, you'd parse robots.txt more thoroughly
# For pureportal, direct scraping of publication pages is usually allowed.
# However, you should check: https://pureportal.coventry.ac.uk/robots.txt
# For demonstration, we'll assume a delay is sufficient.

USER_AGENT = "CoventryUniversityScholarBot/1.0 (+https://your_website.com/)" # Replace with your info
CRAWL_DELAY = 1 # seconds

def fetch_page(url):
    """Fetches a page with a delay and user-agent."""
    time.sleep(CRAWL_DELAY)
    try:
        response = requests.get(url, headers={'User-Agent': USER_AGENT})
        response.raise_for_status()  # Raise an exception for HTTP errors
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return None

def extract_publication_details(pub_url):
    """Extracts details from a single publication page."""
    html = fetch_page(pub_url)
    if not html:
        return None

    soup = BeautifulSoup(html, 'html.parser')
    
    # Title
    title_tag = soup.find('h1', class_='title')
    title = title_tag.get_text(strip=True) if title_tag else 'N/A'

    # Publication Year (often in citation info or metadata)
    year = 'N/A'
    metadata_items = soup.find_all('li', class_='metadata-item')
    for item in metadata_items:
        if 'Published' in item.get_text(): # Or similar keywords
            year_match = re.search(r'\b\d{4}\b', item.get_text())
            if year_match:
                year = year_match.group(0)
                break
    
    # Authors
    authors = []
    author_links = soup.select('a[rel="Person"]') # Find links to author profiles
    for link in author_links:
        author_name = link.get_text(strip=True)
        author_profile_url = urljoin(BASE_URL, link['href'])
        authors.append({"name": author_name, "profile_url": author_profile_url})

    return {
        "title": title,
        "publication_year": year,
        "authors": authors,
        "publication_url": pub_url,
    }

def crawl_department_publications():
    """Crawls all publications for the department."""
    all_publications = []
    page_num = 1
    
    while True:
        # The Pure Portal often uses a 'page' parameter for pagination
        # Or it might have a 'next' button. We need to inspect the actual pagination scheme.
        # Let's assume a 'page' parameter for now.
        current_page_url = f"{DEPARTMENT_PUBLICATIONS_URL}?page={page_num}"
        print(f"Crawling page: {current_page_url}")
        html = fetch_page(current_page_url)
        if not html:
            break

        soup = BeautifulSoup(html, 'html.parser')
        
        # Find all publication links on the current page
        # The selector might vary, inspect the HTML of the Pure Portal for exact class/structure
        publication_list_items = soup.select('li.list-result-item') # Example selector
        
        if not publication_list_items:
            print("No more publication list items found. End of crawl.")
            break

        for item in publication_list_items:
            link_tag = item.find('a', class_='link') # Adjust selector as needed
            if link_tag and 'href' in link_tag.attrs:
                pub_relative_url = link_tag['href']
                pub_absolute_url = urljoin(BASE_URL, pub_relative_url)
                
                # Check if this publication is already in our data (for updates)
                # For simplicity, we'll just add. A real system would check `publication_url` uniqueness.

                print(f"  Extracting details for: {pub_absolute_url}")
                details = extract_publication_details(pub_absolute_url)
                if details:
                    # Flatten authors for CSV storage
                    author_names = ", ".join([a['name'] for a in details['authors']])
                    author_profile_urls = [a['profile_url'] for a in details['authors']]
                    
                    all_publications.append({
                        "title": details['title'],
                        "publication_year": details['publication_year'],
                        "authors": author_names,
                        "author_profile_urls": "; ".join(author_profile_urls), # Store as semicolon-separated
                        "publication_url": details['publication_url']
                    })
        
        # Check for a "next" page link to determine if there's more to crawl
        # This is a common pattern for pagination.
        next_page_link = soup.find('a', class_='next') # Adjust selector if needed
        if not next_page_link:
            print("No 'next' page link found. End of crawl.")
            break
        
        page_num += 1
        # For demonstration, let's limit to a few pages to avoid long runs
        # if page_num > 3: # Remove this line for full crawl
        #    print("Limited crawl to 3 pages for demo purposes.")
        #    break

    df = pd.DataFrame(all_publications)
    print(df)
    df.to_csv(PUBLICATIONS_FILE, index=False)
    print(f"Crawling complete. Data saved to {PUBLICATIONS_FILE}")
    return df

if __name__ == "__main__":
    import re # Import re for regex
    print("Starting crawler...")
    # This function would be called by a scheduler (e.g., cron job or Windows Task Scheduler)
    # For now, we run it manually.
    crawl_result_df = crawl_department_publications()
    print(f"Crawled {len(crawl_result_df)} publications.")