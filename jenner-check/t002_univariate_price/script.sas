/* Adapted from Air.sas (Step for Conversion of char to numeric; STEP 2: Investigating the
   dependent variable) — YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original reads WORK.Import from an uploaded ohio.xlsx, converts host_response_rate /
   host_acceptance_rate from char percentages to numeric with INPUT(..,??best32.), then runs
   PROC UNIVARIATE on Price with a HISTOGRAM/NORMAL, and finally trims outliers with
   WHERE 28 < price < 989 exactly as the author wrote it. Adapted only to seed WORK.Import from
   inline DATALINES instead of the XLSX upload. */

data WORK.Import;
    infile datalines dsd truncover;
    input id neighbourhood_cleansed :$20. room_type :$20. accommodates bathrooms bedrooms beds
          price host_response_rate :$10. host_acceptance_rate :$10.;
    datalines;
1001,Short North,Entire home/apt,4,2,2,2,145,95%,88%
1002,German Village,Private room,2,1,1,1,68,100%,92%
1003,Clintonville,Entire home/apt,6,2,3,4,210,89%,75%
1004,Downtown,Entire home/apt,3,1,1,2,132,,90%
1005,Victorian Village,Private room,2,1,1,1,59,97%,
1006,Grandview Heights,Entire home/apt,5,2,2,3,175,100%,100%
1007,Italian Village,Entire home/apt,4,1,2,2,120,92%,80%
1008,Short North,Private room,1,1,1,1,55,88%,70%
1009,Olde Towne East,Entire home/apt,8,3,4,5,1200,100%,95%
1010,Clintonville,Private room,2,1,1,1,18,,
1011,Downtown,Entire home/apt,4,2,2,2,142,93%,85%
1012,Merion Village,Private room,2,1,1,1,73,90%,82%
;
run;

/*Step for Conversion of char to numeric */
data WORK.Import;
    set WORK.Import;
    /* Attempt to convert and handle possible errors */
    host_response_rate_num = input(host_response_rate, ??best32.);
    host_acceptance_rate_num = input(host_acceptance_rate, ??best32.);
    drop host_response_rate host_acceptance_rate;
    rename host_response_rate_num = host_response_rate;
    rename host_acceptance_rate_num = host_acceptance_rate;
run;

/* STEP 2: Investigating the dependent variable */

*Checking for missing or nonsensical values;
proc univariate data=WORK.Import;
	var Price;
	histogram / normal;
run;

*Target variable Data Transformation & Outliers Elimination;
data WORK.Airbnb;
    set WORK.Import;
    where 28 < price < 989;
    Price_Log = log(Price);
run;

*Checking the Transformed Target Variable;
proc univariate data=WORK.Airbnb;
	var Price_Log;
	histogram / normal;
run;
