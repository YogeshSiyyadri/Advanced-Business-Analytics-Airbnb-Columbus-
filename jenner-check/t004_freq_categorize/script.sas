/* Adapted from Air.sas (Checking levels in numeric variables; Collapsing numeric variables into
   Categories) — YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original runs PROC FREQ NLEVELS on accommodates/availability_30/bathrooms/bedrooms/beds, then
   a DATA step that buckets accommodates, availability_30, bathrooms, bedrooms and beds into the
   author's own named categories (Very_Small/Small/Medium/Large, Booked/Low/Medium/High,
   Nil/Normal/Extra/Luxury, Single/Double/Extra). Adapted only to seed WORK.Airbnb from inline
   DATALINES instead of the XLSX upload; every threshold and category label is unchanged. */

data WORK.Airbnb;
    infile datalines dsd truncover;
    input accommodates bathrooms bedrooms beds availability_30;
    datalines;
2,1,1,1,0
4,1.5,2,2,5
6,2,3,4,15
1,1,1,1,25
8,3,4,5,2
3,1,1,2,18
5,2,2,3,9
2,0.5,1,1,29
16,4,5,9,0
4,2,2,2,12
;
run;

*Checking levels in numeric variables;
proc freq data=WORK.Airbnb nlevels;
  tables accommodates availability_30 bathrooms bedrooms beds;
run;

*Collapsing numeric variables into Categories;
data WORK.Airbnb;
    set WORK.Airbnb;

	/* Categorize accommodates */
    if accommodates <= 2 then
        accom_cat = 'Very_Small';
    else if accommodates <= 4 then
        accom_cat = 'Small';
    else if accommodates <= 6 then
        accom_cat = 'Medium';
    else
        accom_cat = 'Large';

    /* Categorize availability_30 */
    if availability_30 = 0 then avail_cat = "Booked";
  	else if availability_30 <= 10 then avail_cat = "Low";
  	else if availability_30 <= 20 then avail_cat = "Medium";
  	else avail_cat = "High";


	/* Categorize bathrooms */
	if bathrooms = 0 then bath_cat = "Nil";
  	else if bathrooms in (0.5, 1, 1.5) then bath_cat = "Normal";
  	else if bathrooms in (2, 2.5) then bath_cat = "Extra";
  	else if bathrooms in (3, 3.5, 4) then bath_cat = "Luxury";

	/* Categorize bedrooms */
	if bedrooms = 1 then bedrooms_cat = "Single";
  	else if bedrooms = 2 then bedrooms_cat = "Double";
  	else if bedrooms > 2 then bedrooms_cat = "Extra";

	/* Categorize beds*/
    if beds = 1 then beds_Cat = "Single";
  	else if beds = 2 then beds_Cat = "Double";
  	else if beds > 2 then beds_Cat = "Extra";
run;

proc print data=WORK.Airbnb noobs;
    var accommodates accom_cat availability_30 avail_cat bathrooms bath_cat bedrooms bedrooms_cat beds beds_Cat;
run;
