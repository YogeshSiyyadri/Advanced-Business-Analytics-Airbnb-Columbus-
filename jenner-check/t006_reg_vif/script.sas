/* Adapted from Air.sas (Checking VIFs by building a stepwise model) —
   YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original runs PROC REG with SELECTION=FORWARD and VIF COLLIN over the full predictor set
   (host_response_rate, host_acceptance_rate, minimum_nights, maximum_nights, beds_per_person,
   bath_per_person, number_of_reviews, review_scores_*, reviews_per_month) against Price_Log.
   Adapted only to seed WORK.Airbnb from inline DATALINES instead of the XLSX upload; the MODEL
   statement, SELECTION method, and VIF/COLLIN options are unchanged. */

data WORK.Airbnb;
    infile datalines dsd truncover;
    input Price_Log host_response_rate host_acceptance_rate minimum_nights maximum_nights
          beds_per_person bath_per_person number_of_reviews review_scores_rating
          review_scores_accuracy review_scores_cleanliness review_scores_checkin
          review_scores_communication review_scores_location review_scores_value
          reviews_per_month;
    datalines;
4.97,0.95,0.88,1,365,1.0,0.5,34,4.8,4.9,4.7,4.9,4.8,4.7,4.6,1.8
4.22,1,0.92,2,90,0.5,0.5,58,4.9,4.9,4.9,5,4.9,4.8,4.9,3.2
5.35,0.89,0.75,3,1125,0.67,0.33,12,4.5,4.6,4.4,4.7,4.6,4.5,4.4,0.9
4.88,0.97,0.9,1,30,0.5,0.5,7,4.2,4.3,4.1,4.5,4.4,4.0,4.1,0.6
4.08,0.97,0.85,5,60,0.5,0.5,21,4.9,5,4.8,4.9,4.9,4.8,4.9,2.1
5.16,1,1,2,1125,0.6,0.4,45,4.95,4.9,4.9,5,5,4.9,4.9,4.5
4.79,0.92,0.8,1,180,0.5,0.25,3,4.4,4.4,4.3,4.5,4.4,4.3,4.3,0.3
4.01,0.88,0.7,7,14,1.0,1.0,2,4.0,4.1,3.9,4.2,4.0,3.8,3.9,0.4
5.58,1,0.95,1,365,0.63,0.38,67,4.85,4.9,4.8,4.9,4.9,4.8,4.85,4.1
3.89,0.9,0.82,30,365,0.5,0.5,0,4.3,4.4,4.2,4.5,4.4,4.2,4.3,0.2
;
run;

*Checking VIFs by building a stepwise model;
proc reg data=WORK.Airbnb plots=all;
	model Price_Log= host_response_rate host_acceptance_rate minimum_nights maximum_nights
	beds_per_person bath_per_person number_of_reviews review_scores_rating review_scores_accuracy
	review_scores_cleanliness review_scores_checkin review_scores_communication
	review_scores_location review_scores_value reviews_per_month/ selection=forward
	VIF COLLIN;
run;
