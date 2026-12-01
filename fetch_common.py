"""Shared helpers for the two Wikimedia Commons fetchers."""
import time, urllib.request

UA = {"User-Agent": "clip-search-demo/1.0"}
API = "https://commons.wikimedia.org/w/api.php"
SUBJECTS = ["dog running beach", "dog swimming", "cat playing", "horse galloping", "elephant walking",
 "penguins walking", "bees on flower", "butterfly", "fish swimming reef", "jellyfish", "waterfall",
 "ocean waves", "volcano eruption lava", "snowfall", "lightning storm", "campfire", "steam locomotive",
 "tram city street", "airplane landing", "rocket launch", "sailing boat", "helicopter flying",
 "cycling race", "skateboarding", "surfing wave", "rock climbing", "playing guitar", "playing piano",
 "cooking pan", "pouring coffee", "blacksmith forging", "pottery wheel", "traffic night timelapse",
 "clouds timelapse", "robot arm", "3d printer printing"]

def get(url):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:
            err = e; time.sleep(8 * (i + 1))
    raise err
