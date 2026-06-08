import requests
import json

lat = 18.9220
lon = 72.8347
start = "2024-01-01"
end = "2024-01-10"

# Fetch marine data
url = f"https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}&hourly=wave_height,ocean_current_velocity&timezone=Asia%2FKolkata&start_date={start}&end_date={end}"
try:
    res = requests.get(url).json()
    print("Marine data keys:", res.keys())
    if "hourly" in res:
        print("Hourly keys:", res["hourly"].keys())
        print("First 5 wave_height:", res["hourly"]["wave_height"][:5])
except Exception as e:
    print(e)
    
# Fetch rainfall data (weather api)
weather_url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}&hourly=precipitation&timezone=Asia%2FKolkata"
try:
    res2 = requests.get(weather_url).json()
    if "hourly" in res2:
        print("Precipitation first 5:", res2["hourly"]["precipitation"][:5])
except Exception as e:
    print(e)
