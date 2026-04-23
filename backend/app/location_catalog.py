from __future__ import annotations


STATE_CITY_CATALOG: dict[str, dict[str, object]] = {
    "AL": {"name": "Alabama", "center": (32.8067, -86.7911), "cities": ["Birmingham", "Montgomery", "Mobile", "Huntsville", "Tuscaloosa", "Hoover", "Auburn", "Dothan", "Decatur", "Madison", "Florence", "Gadsden", "Prattville", "Alabaster", "Opelika"]},
    "AK": {"name": "Alaska", "center": (61.3707, -152.4044), "cities": ["Anchorage", "Fairbanks", "Juneau", "Sitka", "Ketchikan", "Wasilla", "Kenai", "Kodiak", "Bethel", "Palmer", "Homer", "Soldotna", "Nome", "Valdez", "Seward"]},
    "AZ": {"name": "Arizona", "center": (33.7298, -111.4312), "cities": ["Phoenix", "Tucson", "Mesa", "Chandler", "Scottsdale", "Glendale", "Gilbert", "Tempe", "Peoria", "Surprise", "Yuma", "Flagstaff", "Goodyear", "Avondale", "Lake Havasu City"]},
    "AR": {"name": "Arkansas", "center": (34.9697, -92.3731), "cities": ["Little Rock", "Fort Smith", "Fayetteville", "Springdale", "Jonesboro", "North Little Rock", "Conway", "Rogers", "Bentonville", "Pine Bluff", "Hot Springs", "Benton", "Texarkana", "Sherwood", "Russellville"]},
    "CA": {"name": "California", "center": (36.1162, -119.6816), "cities": ["Los Angeles", "San Diego", "San Jose", "San Francisco", "Fresno", "Sacramento", "Long Beach", "Oakland", "Bakersfield", "Anaheim", "Santa Ana", "Riverside", "Stockton", "Irvine", "Chula Vista"]},
    "CO": {"name": "Colorado", "center": (39.0598, -105.3111), "cities": ["Denver", "Colorado Springs", "Aurora", "Fort Collins", "Lakewood", "Thornton", "Arvada", "Westminster", "Pueblo", "Centennial", "Boulder", "Greeley", "Longmont", "Loveland", "Grand Junction"]},
    "CT": {"name": "Connecticut", "center": (41.5978, -72.7554), "cities": ["Bridgeport", "New Haven", "Stamford", "Hartford", "Waterbury", "Norwalk", "Danbury", "New Britain", "West Hartford", "Greenwich", "Hamden", "Meriden", "Bristol", "Manchester", "Middletown"]},
    "DE": {"name": "Delaware", "center": (39.3185, -75.5071), "cities": ["Wilmington", "Dover", "Newark", "Middletown", "Smyrna", "Milford", "Seaford", "Georgetown", "Elsmere", "New Castle", "Millsboro", "Laurel", "Harrington", "Camden", "Clayton"]},
    "FL": {"name": "Florida", "center": (27.7663, -81.6868), "cities": ["Jacksonville", "Miami", "Tampa", "Orlando", "St. Petersburg", "Hialeah", "Tallahassee", "Fort Lauderdale", "Port St. Lucie", "Cape Coral", "Pembroke Pines", "Hollywood", "Gainesville", "Miramar", "Coral Springs"]},
    "GA": {"name": "Georgia", "center": (33.0406, -83.6431), "cities": ["Atlanta", "Augusta", "Columbus", "Macon", "Savannah", "Athens", "Sandy Springs", "Roswell", "Johns Creek", "Warner Robins", "Albany", "Alpharetta", "Marietta", "Valdosta", "Smyrna"]},
    "HI": {"name": "Hawaii", "center": (21.0943, -157.4983), "cities": ["Honolulu", "East Honolulu", "Pearl City", "Hilo", "Kailua", "Waipahu", "Kaneohe", "Mililani", "Kahului", "Ewa Gentry", "Kihei", "Makakilo", "Wahiawa", "Wailuku", "Kapaa"]},
    "ID": {"name": "Idaho", "center": (44.2405, -114.4788), "cities": ["Boise", "Meridian", "Nampa", "Idaho Falls", "Caldwell", "Pocatello", "Coeur d'Alene", "Twin Falls", "Lewiston", "Post Falls", "Rexburg", "Moscow", "Eagle", "Kuna", "Ammon"]},
    "IL": {"name": "Illinois", "center": (40.3495, -88.9861), "cities": ["Chicago", "Aurora", "Naperville", "Joliet", "Rockford", "Springfield", "Elgin", "Peoria", "Champaign", "Waukegan", "Cicero", "Bloomington", "Arlington Heights", "Evanston", "Schaumburg"]},
    "IN": {"name": "Indiana", "center": (39.8494, -86.2583), "cities": ["Indianapolis", "Fort Wayne", "Evansville", "South Bend", "Carmel", "Fishers", "Bloomington", "Hammond", "Gary", "Lafayette", "Muncie", "Terre Haute", "Kokomo", "Anderson", "Noblesville"]},
    "IA": {"name": "Iowa", "center": (42.0115, -93.2105), "cities": ["Des Moines", "Cedar Rapids", "Davenport", "Sioux City", "Iowa City", "Waterloo", "Ames", "West Des Moines", "Council Bluffs", "Ankeny", "Dubuque", "Urbandale", "Cedar Falls", "Marion", "Bettendorf"]},
    "KS": {"name": "Kansas", "center": (38.5266, -96.7265), "cities": ["Wichita", "Overland Park", "Kansas City", "Olathe", "Topeka", "Lawrence", "Shawnee", "Manhattan", "Lenexa", "Salina", "Hutchinson", "Leavenworth", "Leawood", "Dodge City", "Garden City"]},
    "KY": {"name": "Kentucky", "center": (37.6681, -84.6701), "cities": ["Louisville", "Lexington", "Bowling Green", "Owensboro", "Covington", "Richmond", "Georgetown", "Florence", "Hopkinsville", "Nicholasville", "Elizabethtown", "Henderson", "Frankfort", "Jeffersontown", "Paducah"]},
    "LA": {"name": "Louisiana", "center": (31.1695, -91.8678), "cities": ["New Orleans", "Baton Rouge", "Shreveport", "Lafayette", "Lake Charles", "Kenner", "Bossier City", "Monroe", "Alexandria", "Houma", "Marrero", "New Iberia", "Slidell", "Central", "Ruston"]},
    "ME": {"name": "Maine", "center": (44.6939, -69.3819), "cities": ["Portland", "Lewiston", "Bangor", "South Portland", "Auburn", "Biddeford", "Sanford", "Saco", "Augusta", "Westbrook", "Waterville", "Presque Isle", "Brewer", "Bath", "Ellsworth"]},
    "MD": {"name": "Maryland", "center": (39.0639, -76.8021), "cities": ["Baltimore", "Frederick", "Rockville", "Gaithersburg", "Bowie", "Hagerstown", "Annapolis", "College Park", "Salisbury", "Laurel", "Greenbelt", "Cumberland", "Westminster", "Hyattsville", "Takoma Park"]},
    "MA": {"name": "Massachusetts", "center": (42.2302, -71.5301), "cities": ["Boston", "Worcester", "Springfield", "Cambridge", "Lowell", "Brockton", "Quincy", "Lynn", "New Bedford", "Fall River", "Newton", "Somerville", "Lawrence", "Framingham", "Haverhill"]},
    "MI": {"name": "Michigan", "center": (43.3266, -84.5361), "cities": ["Detroit", "Grand Rapids", "Warren", "Sterling Heights", "Ann Arbor", "Lansing", "Flint", "Dearborn", "Livonia", "Troy", "Westland", "Farmington Hills", "Kalamazoo", "Wyoming", "Southfield"]},
    "MN": {"name": "Minnesota", "center": (45.6945, -93.9002), "cities": ["Minneapolis", "St. Paul", "Rochester", "Duluth", "Bloomington", "Brooklyn Park", "Plymouth", "Woodbury", "Lakeville", "Blaine", "Maple Grove", "St. Cloud", "Eagan", "Eden Prairie", "Coon Rapids"]},
    "MS": {"name": "Mississippi", "center": (32.7416, -89.6787), "cities": ["Jackson", "Gulfport", "Southaven", "Biloxi", "Hattiesburg", "Olive Branch", "Tupelo", "Meridian", "Greenville", "Madison", "Ridgeland", "Clinton", "Pearl", "Horn Lake", "Oxford"]},
    "MO": {"name": "Missouri", "center": (38.4561, -92.2884), "cities": ["Kansas City", "St. Louis", "Springfield", "Columbia", "Independence", "Lee's Summit", "O'Fallon", "St. Joseph", "St. Charles", "Blue Springs", "Florissant", "Joplin", "Chesterfield", "Jefferson City", "Cape Girardeau"]},
    "MT": {"name": "Montana", "center": (46.9219, -110.4544), "cities": ["Billings", "Missoula", "Great Falls", "Bozeman", "Butte", "Helena", "Kalispell", "Havre", "Anaconda", "Miles City", "Belgrade", "Livingston", "Laurel", "Whitefish", "Lewistown"]},
    "NE": {"name": "Nebraska", "center": (41.1254, -98.2681), "cities": ["Omaha", "Lincoln", "Bellevue", "Grand Island", "Kearney", "Fremont", "Hastings", "Norfolk", "North Platte", "Columbus", "Papillion", "La Vista", "Scottsbluff", "South Sioux City", "Beatrice"]},
    "NV": {"name": "Nevada", "center": (38.3135, -117.0554), "cities": ["Las Vegas", "Henderson", "Reno", "North Las Vegas", "Sparks", "Carson City", "Fernley", "Elko", "Mesquite", "Boulder City", "Fallon", "Winnemucca", "West Wendover", "Ely", "Yerington"]},
    "NH": {"name": "New Hampshire", "center": (43.4525, -71.5639), "cities": ["Manchester", "Nashua", "Concord", "Derry", "Dover", "Rochester", "Salem", "Merrimack", "Londonderry", "Hudson", "Keene", "Bedford", "Portsmouth", "Goffstown", "Laconia"]},
    "NJ": {"name": "New Jersey", "center": (40.2989, -74.5210), "cities": ["Newark", "Jersey City", "Paterson", "Elizabeth", "Edison", "Woodbridge", "Lakewood", "Toms River", "Hamilton", "Trenton", "Clifton", "Camden", "Brick", "Cherry Hill", "Passaic"]},
    "NM": {"name": "New Mexico", "center": (34.8405, -106.2485), "cities": ["Albuquerque", "Las Cruces", "Rio Rancho", "Santa Fe", "Roswell", "Farmington", "Clovis", "Hobbs", "Alamogordo", "Carlsbad", "Gallup", "Los Lunas", "Deming", "Sunland Park", "Las Vegas"]},
    "NY": {"name": "New York", "center": (42.1657, -74.9481), "cities": ["New York", "Buffalo", "Rochester", "Yonkers", "Syracuse", "Albany", "New Rochelle", "Mount Vernon", "Schenectady", "Utica", "White Plains", "Hempstead", "Troy", "Niagara Falls", "Binghamton"]},
    "NC": {"name": "North Carolina", "center": (35.6301, -79.8064), "cities": ["Charlotte", "Raleigh", "Greensboro", "Durham", "Winston-Salem", "Fayetteville", "Cary", "Wilmington", "High Point", "Concord", "Asheville", "Greenville", "Gastonia", "Jacksonville", "Chapel Hill"]},
    "ND": {"name": "North Dakota", "center": (47.5289, -99.7840), "cities": ["Fargo", "Bismarck", "Grand Forks", "Minot", "West Fargo", "Williston", "Dickinson", "Mandan", "Jamestown", "Wahpeton", "Devils Lake", "Valley City", "Grafton", "Beulah", "Rugby"]},
    "OH": {"name": "Ohio", "center": (40.3888, -82.7649), "cities": ["Columbus", "Cleveland", "Cincinnati", "Toledo", "Akron", "Dayton", "Parma", "Canton", "Youngstown", "Lorain", "Hamilton", "Springfield", "Kettering", "Elyria", "Lakewood"]},
    "OK": {"name": "Oklahoma", "center": (35.5653, -96.9289), "cities": ["Oklahoma City", "Tulsa", "Norman", "Broken Arrow", "Edmond", "Lawton", "Moore", "Midwest City", "Enid", "Stillwater", "Muskogee", "Bartlesville", "Owasso", "Shawnee", "Yukon"]},
    "OR": {"name": "Oregon", "center": (44.5720, -122.0709), "cities": ["Portland", "Eugene", "Salem", "Gresham", "Hillsboro", "Bend", "Beaverton", "Medford", "Springfield", "Corvallis", "Albany", "Tigard", "Lake Oswego", "Keizer", "Grants Pass"]},
    "PA": {"name": "Pennsylvania", "center": (40.5908, -77.2098), "cities": ["Philadelphia", "Pittsburgh", "Allentown", "Erie", "Reading", "Scranton", "Bethlehem", "Lancaster", "Harrisburg", "Altoona", "York", "State College", "Wilkes-Barre", "Chester", "Lebanon"]},
    "RI": {"name": "Rhode Island", "center": (41.6809, -71.5118), "cities": ["Providence", "Warwick", "Cranston", "Pawtucket", "East Providence", "Woonsocket", "Newport", "Central Falls", "Westerly", "North Providence", "South Kingstown", "Coventry", "Cumberland", "Johnston", "Bristol"]},
    "SC": {"name": "South Carolina", "center": (33.8569, -80.9450), "cities": ["Charleston", "Columbia", "North Charleston", "Mount Pleasant", "Rock Hill", "Greenville", "Summerville", "Sumter", "Goose Creek", "Hilton Head Island", "Florence", "Spartanburg", "Aiken", "Myrtle Beach", "Anderson"]},
    "SD": {"name": "South Dakota", "center": (44.2998, -99.4388), "cities": ["Sioux Falls", "Rapid City", "Aberdeen", "Brookings", "Watertown", "Mitchell", "Yankton", "Pierre", "Huron", "Vermillion", "Spearfish", "Brandon", "Box Elder", "Madison", "Sturgis"]},
    "TN": {"name": "Tennessee", "center": (35.7478, -86.6923), "cities": ["Nashville", "Memphis", "Knoxville", "Chattanooga", "Clarksville", "Murfreesboro", "Franklin", "Johnson City", "Jackson", "Hendersonville", "Kingsport", "Bartlett", "Smyrna", "Collierville", "Cleveland"]},
    "TX": {"name": "Texas", "center": (31.0545, -97.5635), "cities": ["Houston", "San Antonio", "Dallas", "Austin", "Fort Worth", "El Paso", "Arlington", "Corpus Christi", "Plano", "Lubbock", "Laredo", "Irving", "Frisco", "McKinney", "Garland"]},
    "UT": {"name": "Utah", "center": (40.1500, -111.8624), "cities": ["Salt Lake City", "West Valley City", "Provo", "West Jordan", "Orem", "Sandy", "Ogden", "St. George", "Layton", "South Jordan", "Lehi", "Millcreek", "Taylorsville", "Logan", "Murray"]},
    "VT": {"name": "Vermont", "center": (44.0459, -72.7107), "cities": ["Burlington", "South Burlington", "Rutland", "Barre", "Montpelier", "Winooski", "St. Albans", "Newport", "Vergennes", "Essex Junction", "Bennington", "Brattleboro", "Hartford", "Milton", "Colchester"]},
    "VA": {"name": "Virginia", "center": (37.7693, -78.1700), "cities": ["Virginia Beach", "Chesapeake", "Norfolk", "Richmond", "Arlington", "Newport News", "Alexandria", "Hampton", "Roanoke", "Portsmouth", "Suffolk", "Lynchburg", "Harrisonburg", "Leesburg", "Charlottesville"]},
    "WA": {"name": "Washington", "center": (47.4009, -121.4905), "cities": ["Seattle", "Spokane", "Tacoma", "Vancouver", "Bellevue", "Kent", "Everett", "Renton", "Spokane Valley", "Federal Way", "Yakima", "Kirkland", "Bellingham", "Auburn", "Kennewick"]},
    "WV": {"name": "West Virginia", "center": (38.4912, -80.9545), "cities": ["Charleston", "Huntington", "Morgantown", "Parkersburg", "Wheeling", "Weirton", "Fairmont", "Martinsburg", "Beckley", "Clarksburg", "South Charleston", "St. Albans", "Vienna", "Bluefield", "Moundsville"]},
    "WI": {"name": "Wisconsin", "center": (44.2685, -89.6165), "cities": ["Milwaukee", "Madison", "Green Bay", "Kenosha", "Racine", "Appleton", "Waukesha", "Eau Claire", "Oshkosh", "Janesville", "West Allis", "La Crosse", "Sheboygan", "Wauwatosa", "Fond du Lac"]},
    "WY": {"name": "Wyoming", "center": (42.7560, -107.3025), "cities": ["Cheyenne", "Casper", "Laramie", "Gillette", "Rock Springs", "Sheridan", "Green River", "Evanston", "Riverton", "Jackson", "Cody", "Rawlins", "Lander", "Torrington", "Powell"]},
}


REAL_CITY_COORDS: dict[tuple[str, str], tuple[float, float]] = {
    ("frisco", "tx"): (33.1507, -96.8236),
    ("plano", "tx"): (33.0198, -96.6989),
    ("mckinney", "tx"): (33.1972, -96.6398),
    ("dallas", "tx"): (32.7767, -96.7970),
    ("austin", "tx"): (30.2672, -97.7431),
    ("houston", "tx"): (29.7604, -95.3698),
}


def normalize_state(value: str) -> str:
    cleaned = (value or "").strip().lower()
    for abbr, info in STATE_CITY_CATALOG.items():
        if cleaned in {abbr.lower(), str(info["name"]).lower()}:
            return abbr.lower()
    return cleaned


def city_state_coords() -> dict[tuple[str, str], tuple[float, float]]:
    coords = dict(REAL_CITY_COORDS)
    for state, info in STATE_CITY_CATALOG.items():
        center_lat, center_lon = info["center"]
        for idx, city in enumerate(info["cities"]):
            key = (city.lower(), state.lower())
            if key in coords:
                continue
            row = idx // 5
            col = idx % 5
            lat_offset = (row - 1) * 0.18
            lon_offset = (col - 2) * 0.22
            coords[key] = (round(center_lat + lat_offset, 4), round(center_lon + lon_offset, 4))
    return coords


def locations_response() -> list[dict[str, object]]:
    return [
        {
            "state": state,
            "name": str(info["name"]),
            "cities": list(info["cities"]),
        }
        for state, info in sorted(STATE_CITY_CATALOG.items())
    ]


def supported_city_labels_for_state(state: str) -> str:
    normalized = normalize_state(state).upper()
    info = STATE_CITY_CATALOG.get(normalized)
    if not info:
        return "Select a state from the dropdown to view supported demo cities."
    return ", ".join(f"{city}, {normalized}" for city in info["cities"])
