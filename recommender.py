import os
import numpy as np
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# restaurants.json should be in the same directory as this script - obtained via Google Places API

with open("restaurants.json") as f:
    data = json.load(f)

# Dataframe containing data from .json file
df = pd.DataFrame(data["restaurants"])

feature_cols = ["price_level", "lively", "intimate", "casual", "trendy"]
# Array containing only features used for clustering
X = df[feature_cols].to_numpy()

scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)

# GMM fitted to scaled features - will fine tune hyperparameters later.
gmm = GaussianMixture(n_components=5, random_state=42)
gmm.fit(X_scaled)
# labels indicating assigned cluster for each restaurant in dataframe
labels = gmm.predict(X_scaled)

# preferences: { price_level: a, lively: b, intimate: c, casual: d, trendy: e }
# constraints: {cuisine: [italian, chinese], location: [downtown, uptown], ...}
def recommend(preferences, constraints):
    """
    Recommends restuarants according to preferences and constraints. Returns a list of dictionaries containing restaurant information and scores.
    Only filters based on hard constraints and scores based on preferences and similarity distance.
    """

    WEIGHTS = {"vibe": 0.6, "rating": 0.2, "cuisine": 0.2}

    pref_row = [preferences[c] for c in feature_cols]
    pref_scaled = scaler.transform([pref_row])[0]
    results = []

    # Filter based on constraints
    for i in range(len(X)):
        venue = df.iloc[i]
        
        # Constraints and filter

        budget_max        = constraints.get("budget_max")
        suburbs           = constraints.get("suburbs")
        required_cuisine  = constraints.get("cuisine")
        preferred_cuisine = constraints.get("preferred_cuisine")
        need_veg          = constraints.get("veg", False)
        need_vegan        = constraints.get("vegan", False)
        need_gf           = constraints.get("gluten_free", False)
                
    
        if budget_max is not None and venue["price_level"] > budget_max:
            continue
        if suburbs is not None and venue["suburb"] not in suburbs:
            continue
        if required_cuisine is not None and venue["cuisine"] not in required_cuisine:
            continue
        if need_veg and not venue["veg"]:
            continue
        if need_vegan and not venue["vegan"]:
            continue
        if need_gf and not venue["gluten_free"]:
            continue    

        vibe = 1/(1+np.linalg.norm(X_scaled[i] - pref_scaled))
        rating = (venue["rating"] - 1) / 4

        # Cuisine given weight 1 if no preference to avoid penalizing restaurants with no preferred cuisine
        # If preferred cuisine is specified give weight 1 if restaurant matches preference else 0.
        if not preferred_cuisine:
            cuisine = 1.0
        else:
            cuisine = 1.0 if venue["cuisine"] in preferred_cuisine else 0.0

        scores = {"vibe": vibe, "rating": rating, "cuisine": cuisine}
        final = 0
        for k in WEIGHTS:
            final += scores[k] * WEIGHTS[k]
            
        results.append({
            "name": venue["name"], "suburb": venue["suburb"],
            "cuisine": venue["cuisine"], "price_level": venue["price_level"],
            "rating": venue["rating"], "cluster": int(labels[i]),
            "score": round(final, 3), "breakdown": scores})
    
    return sorted(results, key=lambda x: x["score"], reverse=True)

# Test cases
# picks = recommend(
#     {"price_level": 2, "lively": 0.7, "intimate": 0.1, "casual": 0.6, "trendy": 0.4},
#     {"budget_max": 2, "cuisine": ["Indian", "Vietnamese"]}#, "suburbs": ["Northbridge"]},
# )
# for p in picks:
#     print(p["score"], p["name"], p["suburb"], p["cuisine"])

class SwipeSession:

    def __init__(self, preferences, constraints):
        self.preferences = preferences
        self.constraints = constraints
        self.shortlist = recommend(preferences, constraints)
        self.seen = list()
        self.affinity = dict() # {cluster_ID: affinity}
        self.mode = "explore" # explore or exploit
        self.current_lane = int() # cluster ID of current lane
        self.consec_nos = 0 # number of consecutive nos in current lane
        self.explored_lanes = list() # list of lanes explored so far
        self.swiped_yes = list() # list of venues swiped yes

    def next_card(self):

        # If all venues seen - return None
        if all(venue["name"] in self.seen for venue in self.shortlist):
            return None
    
        for venue in self.shortlist:
            venue_cluster = venue["cluster"]

            if self.mode == "exploit":
                if venue["name"] not in self.seen and venue_cluster == self.current_lane:
                    self.seen.append(venue["name"])
                    return venue
                
            elif self.mode == "explore" and venue_cluster not in self.explored_lanes:
                if venue["name"] not in self.seen:
                    self.seen.append(venue["name"])
                    self.explored_lanes.append(venue_cluster)
                    self.current_lane = venue_cluster
                    return venue
                
            elif self.mode == "explore" and venue_cluster in self.explored_lanes:
                if venue["name"] not in self.seen:
                    self.seen.append(venue["name"])
                    return venue

        # Triggered when trying to exploit a lane with no venues leftover.     
        if self.mode == "exploit":
            self.mode = "explore"
            self.current_lane = None
            self.consec_nos = 0
            return self.next_card()
                
        return None
    
    def swipe(self, venue, like: bool):
        venue_cluster = venue["cluster"]

        if like == True:
            self.affinity[venue_cluster] = self.affinity.get(venue_cluster, 0) + 1
            self.consec_nos = 0
            self.current_lane = venue_cluster
            self.mode = "exploit"
            self.swiped_yes.append(venue["name"])

        else:
            self.consec_nos += 1
            if self.consec_nos >= 2:
                self.mode = "explore"
                self.current_lane = None
                self.consec_nos = 0

        return self.next_card()

# Test cases - made by claude
s = SwipeSession({"price_level":2,"lively":0.5,"intimate":0.5,"casual":0.5,"trendy":0.5}, {})
c = s.next_card()
count = 0
while c:
    count += 1
    print(f'{count:2} | mode={s.mode:8} lane={s.current_lane} | {c["name"]} (cluster {c["cluster"]})')
    c = s.swipe(c, like=(c["cluster"] == 2))   # only ever likes cluster 2
print("total shown:", count, "| unique:", len(set(s.seen)))

s = SwipeSession({"price_level":2,"lively":0.5,"intimate":0.5,"casual":0.5,"trendy":0.5}, {})
c = s.next_card(); count = 0
while c:
    count += 1
    print(f'{count:2} | {s.mode:8} lane={s.current_lane} nos={s.consec_nos} | {c["name"]} (c{c["cluster"]})')
    c = s.swipe(c, like=False)   # reject everything
print("shown:", count, "unique:", len(set(s.seen)))