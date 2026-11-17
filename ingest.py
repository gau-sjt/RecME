# Ingest data from Places API and store in a .json file for recommender.py to use
# Current file for restaurants. Can use file as a template for hospitality venues in the future.
# Will test and implement more vibe vector features later. only 4 features used so far.
from dotenv import load_dotenv
import os, math, json, requests # type: ignore
from google.maps import places_v1 # type: ignore
from google.protobuf.json_format import MessageToDict # type: ignore
from anthropic import Anthropic # type: ignore
from pathlib import Path
from google.type import latlng_pb2 # type: ignore
from collections import Counter

load_dotenv()

GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

anthropic_client = Anthropic()
model = "claude-haiku-4-5-20251001"   # I still need to test between models to find suitable one that balances cost and performance but have set haiku for now

CACHE = Path("geocode_cache.json")
LOCATION_DETAILS_CACHE = Path("location_details.json")
PREF_VECTORS_CACHE = Path("preference_vector_cache.json")

if LOCATION_DETAILS_CACHE.exists():
    location_details_cache = json.loads(LOCATION_DETAILS_CACHE.read_text())
else:
    location_details_cache = {}

if PREF_VECTORS_CACHE.exists():
    preference_cache = json.loads(PREF_VECTORS_CACHE.read_text())
else:
    preference_cache = {}

CUISINE_SUFFIX = "_restaurant"
GENERIC = {"restaurant", "fast_food_restaurant", "meal_takeaway"}

# To allow changes to thresholds later if required
PRICE_RANGE_1 = 25
PRICE_RANGE_2 = 45
PRICE_RANGE_3 = 70

PRICE_ENUM = {
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}

VIBE_KEYS = ("lively", "intimate", "casual", "trendy")  # will test and add more features later for better recommendations.

def is_valid_vector(vector):
    """
    Check if the vector is a dictionary and all key values are present and are floats or ints between 0 and 1. 
    This function is used to validate preferences from LLm before saving to cache.
    """
    verdict = isinstance(vector, dict) and all(isinstance(vector.get(key), (int, float)) and 0 <= vector.get(key) <= 1 for key in VIBE_KEYS)
    return verdict

def _geocode(place_name):
    """
    Gets geocode coordinates of specified place using Geocoding API. 
    Results cached to avoid redundant calls.
    geom is a dictionary containing "location" and "viewport"
    """

    if CACHE.exists():
        cache = json.loads(CACHE.read_text())
    else:
        cache = {}

    if place_name in cache:
        return cache[place_name]

    r = requests.get("https://maps.googleapis.com/maps/api/geocode/json", params={"address": place_name, "key": GOOGLE_PLACES_API_KEY}).json()

    if r["status"] != "OK":
        raise ValueError(f"Geocode failed for {place_name}: {r['status']}")

    geom = r["results"][0]["geometry"]
    cache[place_name] = geom
    CACHE.write_text(json.dumps(cache))

    return geom

def geocode_bbox(place_name):
    """
    returns northeat and southwest coordinates of desired location.
    tuple containing ((southwest_lat, southwest_lng), (northeast_lat, northeast_lng))
    """

    viewport = _geocode(place_name)["viewport"]

    return ((viewport["southwest"]["lat"], viewport["southwest"]["lng"]), (viewport["northeast"]["lat"], viewport["northeast"]["lng"]))

def geocode_point(place_name):
    """
    returns exact coordinates of desired location
    """

    location = _geocode(place_name)["location"]

    return (location["lat"], location["lng"])

def generate_grid(bbox, grid_km=2):
    """
    Generatates a list of points (lat, lng) within bbox to be used in nearby_seach()
    """
    (sw_lat, sw_lng), (ne_lat, ne_lng) = bbox
    lat_step = grid_km / 111.0
    lng_step = grid_km / (111.0 * math.cos(math.radians((sw_lat + ne_lat) / 2)))

    points = []
    lat = sw_lat

    while lat <= ne_lat:
        lng = sw_lng
        while lng <= ne_lng:
            points.append((lat, lng))
            lng += lng_step
        lat += lat_step

    return points

def nearby_search(lat, lng, radius_m=1500):
    """
    For each point returned by generate_grid(), search for nearby venues using Places API.
    Returns a set of unique place IDs for venues within and nearby specified area.
    """
    client = places_v1.PlacesClient(client_options={"api_key": GOOGLE_PLACES_API_KEY})

    request = places_v1.SearchNearbyRequest(
        location_restriction=places_v1.SearchNearbyRequest.LocationRestriction(circle=places_v1.Circle(center=latlng_pb2.LatLng(latitude=lat, longitude=lng), radius=radius_m)),
        included_types=["restaurant"],
        max_result_count=20,
        language_code="en",
    )

    try:
        response = client.search_nearby(
            request=request,
            metadata=[("x-goog-fieldmask", "places.id")],
        )

        return {place.id for place in response.places}
    
    except Exception as e:
        print(f"nearby_search failed at {lat},{lng}: {e}")
        return set()
    

    
def fetch_details(place_id):
    """
    Fetch additional details of venue specified (place_id)
    Checks LOCATION_DETAILS_CACHE to see if entry is already present. Otherwise API call is made
    returns response
    Helper function for derive_features()
    """

    if place_id in location_details_cache:
        return location_details_cache[place_id]

    client = places_v1.PlacesClient(
        client_options={"api_key": GOOGLE_PLACES_API_KEY}
    )

    request = places_v1.GetPlaceRequest(
        name = f"places/{place_id}",
        language_code = "en"
    )

    field_mask = (
        "displayName,formattedAddress,location,rating,addressComponents,"
        "priceRange,priceLevel,userRatingCount,"
        "reviews,types,primaryType,"
        "liveMusic,goodForChildren,goodForGroups,"
        "goodForWatchingSports,outdoorSeating,"
        "servesVegetarianFood,servesBeer,servesWine,servesCocktails"
    )

    try:

        response = client.get_place(
            request=request,
            metadata=[("x-goog-fieldmask", field_mask)]
        )

        place_dict = MessageToDict(response._pb)
        location_details_cache[place_id] = place_dict

        return place_dict

    except Exception as e:
        print(f"An error has occured: {e}")
        return None

def save_locations_cache():
    """
    Save cache after a loop
    """
    LOCATION_DETAILS_CACHE.write_text(json.dumps(location_details_cache))

def save_pref_vectors_cache():
    """
    Save preference vectors cache after a loop
    """
    PREF_VECTORS_CACHE.write_text(json.dumps(preference_cache))

def passes_filters(place:dict):
    """
    Checks whether the location passes constraints
    Helper function for derive_features()
    """
    EXCLUDED_TYPES = {"food_court", "supermarket", "grocery_store", "convenience_store", "asian_grocery_store", "gas_station", "liquor_store", "food_store"}
    min_ratings = 20

    if not place:
        return False
    if not place.get("reviews"):
        return False
    if place.get("userRatingCount", 0) < min_ratings:
        return False
    if place.get("primaryType") in EXCLUDED_TYPES:
        return False
    if not place.get("displayName") or not place.get("location"):
        return False
    return True

def derive_features(place_id):
    place_dict = fetch_details(place_id)
    if passes_filters(place_dict):

        if place_id in preference_cache and is_valid_vector(preference_cache[place_id]):
            return preference_cache[place_id], place_dict

        payload = {}
        system_prompt = """
            You score restaurants on atmosphere dimensions using their reviews and venue attributes. 
            The payload provided consists of various attributes.
            Return false unless a review or attribute explicitly mentions vegan/gluten-free options. Absence of evidence means false.

            Score each 0.0 - 1.0. 
            Anchors:
            lively — noise, energy, bustle.
            0.1 = hushed, calm, you can whisper
            0.5 = moderate hum, normal conversation
            0.9 = loud, buzzing, music, packed

            intimate — suitability for a quiet, close, romantic or one-on-one meal.
            0.1 = bright lights, plastic chairs, counter service
            0.5 = comfortable but unremarkable
            0.9 = dim, softly lit, private tables, date-night

            casual — informality. Can you turn up in a t-shirt?
            0.1 = formal, dressed up, white tablecloth
            0.5 = smart casual
            0.9 = walk in off the street, no fuss

            trendy — how current, styled, or design-conscious.
            0.1 = dated or purely functional
            0.5 = pleasant, unremarkable
            0.9 = deliberately designed, fashionable, Instagram-driven

            Use the venue attributes as strong evidence:
            - goodForChildren true = casual up, intimate down
            - goodForGroups true = lively up, intimate down
            - goodForWatchingSports true = lively up, intimate down
            - liveMusic true = lively up
            - servesCocktails true, goodForChildren false = intimate/trendy up
            Reviews describing decor, lighting, noise, or occasion outweigh attributes.

            Also return:
            - vegan: true only if reviews or attributes clearly indicate vegan options
            - gluten_free: same standard
            - price_level: integer 1 - 4 estimated from reviews (1 = under $25pp, 2 = ~ $40, 3 = ~ $60, 4 = $80+). Return null if unclear.

            Base scores only on evidence given. Where reviews are thin or silent on a dimension,
            score toward the middle (0.4 - 0.6) rather than guessing extremes.

            Return ONLY a JSON object, no prose, no markdown fences:
            {"lively": 0.0, "intimate": 0.0, "casual": 0.0, "trendy": 0.0,
            "vegan": false, "gluten_free": false, "price_level": null}"""

        
        reviews = place_dict.get("reviews")
        place_reviews = []
        for review in reviews:
            text = review.get("text", {}).get("text")
            if text:
                place_review = {"rating" : review.get("rating"), "text" : text}
                place_reviews.append(place_review)

        payload["reviews"] = place_reviews

        pr = place_dict.get("priceRange") or {}
        payload["priceRange"] = {"start" : pr.get("startPrice", {}).get("units"), "end" : pr.get("endPrice", {}).get("units")}

        # 0 is defaulted if entry not present in place_dict. Does not mean False
        payload["userRatingCount"] = place_dict.get("userRatingCount")

        for field in ["displayName", "primaryType", "liveMusic", "goodForChildren", "goodForGroups", "goodForWatchingSports",
          "outdoorSeating", "servesVegetarianFood", "servesBeer", "servesWine", "servesCocktails"]:
            if field in place_dict:
                payload[field] = place_dict[field]

        json_payload = json.dumps(payload)

        message = anthropic_client.messages.create(
            model = model,
            max_tokens = 1024,   # Might change later
            system = system_prompt,
            messages = [
                {"role" : "user", "content" : json_payload}
            ]       
        )

        raw_vector = message.content[0].text
        start, end = raw_vector.find("{"), raw_vector.rfind("}")

        print(repr(raw_vector)) # Will remove later inlcuded it for testing

        try:
            vector = json.loads(raw_vector[start:end + 1])
            
        except Exception as e:
            print(f"bad JSON for {place_id}: {e}")
            return None, None

        if not is_valid_vector(vector):
            print(f"Invalid vector for {place_id}: {vector}")
            return None, None

        preference_cache[place_id] = vector

        return vector, place_dict

    # Place does not pass filter
    else:
        return None, None

def get_price_enum(place_dict, features):
    """
    Get price range from payload. If a price range isnt specified, then LLM predictions is used.
    payload - from derive_features()
    features - feature vector returned by derive_features()
    returns price_level and boolean field indicating whether a price level is present.
    """
    price_range = place_dict.get("priceRange") or {}
    start = int(price_range.get("startPrice", {}).get("units") or 0)
    end = int(price_range.get("endPrice", {}).get("units") or 0)

    vals = []
    price_level = 2
    # Price range specified in API response
    if start or end:
        for value in (start, end):
            if value:
                vals.append(value)

        mid = sum(vals) / len(vals)

        if mid < PRICE_RANGE_1:
            price_level = 1
        elif mid < PRICE_RANGE_2:
            price_level = 2
        elif mid < PRICE_RANGE_3:
            price_level = 3
        else:
            price_level = 4
        return price_level, True
    
    # API response includes priceLevel field
    enum = place_dict.get("priceLevel")
    if enum in PRICE_ENUM:
        return PRICE_ENUM[enum], True
    
    # No priceRange or priceLevel in API response, return LLM prediction
    if features.get("price_level"):
        return features["price_level"], False
    
    # If LLM fails to predict, then assume 2 and return False to indicate actual levels unknown.
    return 2, False

def get_cuisine(place_dict):
    """
    returns cuisne type.
    if no specific type available, primary type is returned or just restaurant
    """
    for type in place_dict.get("types", []):

        if type.endswith(CUISINE_SUFFIX) and type not in GENERIC:
            return type[: -len(CUISINE_SUFFIX)].replace("_", " ").title()
        
    pt = place_dict.get("primaryType")

    return pt.replace("_", " ").title() if pt else "Restaurant"

def get_suburb(place_dict):
    components = place_dict.get("addressComponents")
    targets = ['locality', 'sublocality_level_1', 'neighborhood']

    if components:
        for component in components:
            types = component.get("types", [])
            for component_type in types:
                if any(component_type == target for target in targets):
                    return component.get("longName")
                
    # Suburb not found
    return None

def to_record(place_id, place_dict, features):
    """
    Records all gathered data into json file to be fed into the recommender engine.
    """
    price_level, price_known = get_price_enum(place_dict, features)
    loc = place_dict.get("location", {})

    return {
        "place_id": place_id,
        "name": place_dict.get("displayName", {}).get("text"),
        "suburb": get_suburb(place_dict),
        "cuisine": get_cuisine(place_dict),
        "venue_type": place_dict.get("primaryType"),
        "price_level": price_level,
        "price_known": price_known,
        "rating": place_dict.get("rating"),
        "rating_count": place_dict.get("userRatingCount"),
        "lat": loc.get("latitude"),
        "lng": loc.get("longitude"),
        "lively": features["lively"],
        "intimate": features["intimate"],
        "casual": features["casual"],
        "trendy": features["trendy"],
        "veg": place_dict.get("servesVegetarianFood", False),
        "vegan": features.get("vegan", False),
        "gluten_free": features.get("gluten_free", False),
    }

def ingest_location(location):
    """
    Performs entire pipeline.
    1. Gathers data
    2. Processes data
    3. Derives features
    4. Records and saves dataset
    """
    Path("corpora").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    ids_cache = Path(f"corpora/{location}_ids.json")
    if ids_cache.exists():
        place_ids = set(json.loads(ids_cache.read_text()))

    else:
        bbox = geocode_bbox(location)
        grid = generate_grid(bbox)

        place_ids = set()

        for points in grid:
            lat, lng = points
            raw_places_found = nearby_search(lat, lng)
            place_ids |= raw_places_found
        ids_cache.write_text(json.dumps(list(place_ids)))

    dataset = {"restaurants" : []}

    n = 0

    for place_id in place_ids:
        n += 1
        try:
            features, place_dict = derive_features(place_id)
            if not features:
                continue
            data_entry = to_record(place_id, place_dict, features)
            dataset["restaurants"].append(data_entry)
            

        except Exception as e:
            print(f"{place_id} skipped: {e}")

        if n % 30 == 0:
            save_locations_cache()
            save_pref_vectors_cache()

    save_locations_cache()
    save_pref_vectors_cache()
    Path(f"corpora/{location}.json").write_text(json.dumps({"restaurants": dataset["restaurants"]}, indent=2))

    return dataset
