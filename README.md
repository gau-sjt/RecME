# RecME
Private project for personalised recommendations for restaurants, hotels, attractions, shopping and more.

```ingest.py``` - Responsible to gain data from google Places API and feeding into LLM. Creates personalised vectors which make a part of the dataset that is fed to the GM models for clustering.

```recommender.py``` - Contains the core recommending loop consisting of filter based recommendation. User onboarding achieved by recommending venues from each cluster and updating weights of user preference vector.

```restaurants.json``` - Ignore: It is a hardcoded dataset used to test recommender.py and outlines the structure of the dataset created by ingest.py.

Will update file directory structures soon.
