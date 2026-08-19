/* Adapted from Air.sas (Investigating Character Variables; Categorizing Character Variables) —
   YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original runs PROC FREQ NLEVELS ORDER=FREQ on neighbourhood_cleansed/property_type/room_type,
   then buckets neighbourhood_cleansed into the author's own High/Moderate/Low-Demand groups
   (the exact Columbus, OH neighbourhood lists from the script), property_type into
   Primary/Secondary/Others, and room_type into Home/Room. Adapted only to seed WORK.Airbnb from
   inline DATALINES instead of the XLSX upload; every IN-list and category label is unchanged. */

data WORK.Airbnb;
    infile datalines dsd truncover;
    input neighbourhood_cleansed :$20. property_type :$30. room_type :$20.;
    datalines;
Near North Side,Entire rental unit,Entire home/apt
West Town,Entire condo,Entire home/apt
Uptown,Private room in home,Private room
Hyde Park,Entire home,Entire home/apt
Bronzeville,Shared room in rental unit,Shared room
Lincoln Park,Entire rental unit,Entire home/apt
South Shore,Private room in condo,Private room
Logan Square,Entire serviced apartment,Entire home/apt
Rogers Park,Room in hotel,Hotel room
Douglas,Entire guest suite,Entire home/apt
;
run;

*Investigating Character Variables;
proc freq data=WORK.Airbnb nlevels order=freq;
  tables neighbourhood_cleansed property_type room_type;
run;

*Categorizing Character Variables;
data Work.Airbnb;
    set Work.Airbnb;

    /* Categorizing "neighbourhood_cleansed" */
  	if neighbourhood_cleansed in ('Near North Side', 'West Town', 'Lake View', 'Near West Side',
  	'Logan Square', 'Loop', 'Lincoln Park') then hood_cat = 'High-Demand';
    else if neighbourhood_cleansed in ('Near South Side', 'Lower West Side', 'Uptown',
    'Edgewater', 'Avondale', 'Bridgeport', 'Irving Park', 'Woodlawn', 'Rogers Park',
    'East Garfield Park', 'Grand Boulevard', 'North Center', 'South Shore', 'Lincoln Square',
    'Humboldt Park', 'Hyde Park', 'Douglas', 'West Ridge', 'Portage Park')
    then hood_cat = 'Moderate-Demand';
    else hood_cat = 'Low-Demand';

    /* Categorizing "property_type" */
    if property_type in ('Entire rental unit') then property_cat = 'Primary';
    else if property_type in ('Entire condo', 'Private room in rental unit', 'Entire home',
	'Private room in home', 'Entire serviced apartment', 'Private room in condo',
    'Entire guest suite', 'Room in hotel') then property_cat = 'Secondary';
    else property_cat = 'Others';

    /* Categorizing "room_type" */
    if room_type in ('Entire home/apt') then room_cat = 'Home';
    else room_cat = 'Room';
run;

proc print data=WORK.Airbnb noobs;
    var neighbourhood_cleansed hood_cat property_type property_cat room_type room_cat;
run;
