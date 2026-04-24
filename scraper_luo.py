import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
import time

def scrape_to_csv():
    url = "https://lughayangu.com/post/luo-love-wordsgreetingsdirections-and-basic-conversations"
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    print("📡 Connecting to Lugha Yangu...")
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, 'html.parser')
    
    new_data = []
    
 
    tables = soup.find_all('table')
    for table in tables:
        rows = table.find_all('tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) == 2:
             
                text = cols[1].text.strip()
               
                if text.upper() != "LUO":
                    new_data.append({"text": text, "language": "Luo"})

    df_new = pd.DataFrame(new_data)
    
  
    file_path = 'dataset3.csv'
    if os.path.exists(file_path):
       
        df_new.to_csv(file_path, mode='a', header=False, index=False)
        print(f"✅ Success! Added {len(df_new)} Luo samples to dataset3.csv")
    else:
        df_new.to_csv(file_path, index=False)
        print(f"📁 Created new dataset.csv with {len(df_new)} samples.")

if __name__ == "__main__":
    scrape_to_csv()