/* Adapted from Air.sas (Creating Transformations of Select Predictors; Create correlation
   analysis) — YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original builds min_nights_tf/max_nights_tf/bpp_tf/num_reviews_tf with the author's own
   log()/sqrt() transforms, then runs PROC CORR across them. Adapted only to seed Work.Airbnb
   from inline DATALINES instead of the XLSX upload; the transform formulas and the PROC CORR
   VAR list are unchanged. */

data Work.Airbnb;
    infile datalines dsd truncover;
    input minimum_nights maximum_nights bath_per_person number_of_reviews;
    datalines;
1,365,0.25,34
2,90,0.50,58
3,1125,0.33,12
1,30,0.25,7
5,60,0.20,21
2,1125,0.40,45
1,180,0.25,3
7,14,0.50,2
1,365,0.33,67
30,365,0.50,0
;
run;

*Creating Transformations of Select Predictors;
data WORK.Airbnb;
    set WORK.Airbnb;
	min_nights_tf = log(minimum_nights + 1);
	max_nights_tf  = log(maximum_nights + 1);
	bpp_tf = sqrt(bath_per_person);
	num_reviews_tf = log(number_of_reviews + 1);
run;

/* Create correlation analysis */
proc corr data=Work.airbnb;
	var min_nights_tf max_nights_tf bpp_tf num_reviews_tf;
run;
