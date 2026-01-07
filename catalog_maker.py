import pandas as pd
import numpy as np

def generate_catalog_from_csv(csv_filename):
    """
    Reads a UCS Satellite Database CSV and converts it to a catalog dictionary
    compatible with DepotOptimizer.
    """
    # Load the CSV
    try:
        df = pd.read_csv(csv_filename)
    except FileNotFoundError:
        print(f"Error: File {csv_filename} not found.")
        return None

    # Filter out empty rows (based on Satellite Name)
    if 'Current Official Name of Satellite' in df.columns:
        df = df.dropna(subset=['Current Official Name of Satellite'])
    
    # Helper function to clean numeric strings (remove commas)
    def clean_numeric(x):
        if isinstance(x, str):
            return float(x.replace(',', ''))
        return float(x)

    # Ensure columns exist before processing
    required_cols = ['Perigee (km)', 'Apogee (km)', 'Eccentricity', 'Inclination (degrees)']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Clean data
    df['Perigee (km)'] = df['Perigee (km)'].apply(clean_numeric)
    df['Apogee (km)'] = df['Apogee (km)'].apply(clean_numeric)

    # Calculate Semi-Major Axis Altitude
    # Altitude = (Perigee + Apogee) / 2
    df['altitude'] = (df['Perigee (km)'] + df['Apogee (km)']) / 2

    # Build the list of satellite dictionaries
    satellites_list = []
    for _, row in df.iterrows():
        sat_entry = {
            'name': row['Current Official Name of Satellite'],
            'altitude': row['altitude'],
            'eccentricity': row['Eccentricity'],
            'inclination': row['Inclination (degrees)']
        }
        satellites_list.append(sat_entry)

    # Construct final catalog dictionary
    catalog_data = {
        'satellites': satellites_list
    }

    return catalog_data

if __name__ == "__main__":
    # Example Usage
    file_name = 'UCS-Sat_Database-US-GEO-only.csv'
    
    try:
        catalog = generate_catalog_from_csv(file_name)
        
        print("# Generated Catalog Dictionary")
        print("catalog_data = {")
        print(f"    'satellites': {catalog['satellites']}")
        print("}")
        
        # You can now pass 'catalog' directly to DepotOptimizer:
        # opt = DepotOptimizer(ndraws=100, orbital_data=catalog, ...)
        
    except Exception as e:
        print(f"An error occurred: {e}")