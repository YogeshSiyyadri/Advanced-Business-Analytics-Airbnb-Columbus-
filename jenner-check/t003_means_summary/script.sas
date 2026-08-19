/* Adapted from Air.sas (STEP 3: Investigating the numeric predictors) —
   YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original runs PROC MEANS with a KEEP= dataset option across the numeric predictor block
   (host_response_rate, host_acceptance_rate, accommodates, bathrooms, bedrooms, beds,
   availability_30, number_of_reviews, review_scores_*, reviews_per_month) and N NMISS MIN MAX
   MEAN MEDIAN STD, then imputes missing values with COALESCE() using the author's own mean
   constants. Adapted only to seed WORK.Airbnb from inline DATALINES instead of the XLSX upload;
   the PROC MEANS call, KEEP list, statistics list, and every COALESCE() constant are unchanged. */

data Work.Airbnb;
    infile datalines dsd truncover missover;
    input host_response_rate host_acceptance_rate accommodates bathrooms bedrooms beds
          availability_30 number_of_reviews review_scores_rating review_scores_accuracy
          review_scores_cleanliness review_scores_checkin review_scores_communication
          review_scores_location review_scores_value reviews_per_month;
    datalines;
0.95,0.88,4,2,2,2,12,34,4.8,4.9,4.7,4.9,4.8,4.7,4.6,1.8
1,0.92,2,1,1,1,3,58,4.9,4.9,4.9,5,4.9,4.8,4.9,3.2
0.89,0.75,6,2,3,4,0,12,4.5,4.6,4.4,4.7,4.6,4.5,4.4,0.9
.,0.9,3,1,1,2,25,7,4.2,4.3,4.1,4.5,4.4,4.0,4.1,0.6
0.97,.,2,1,1,1,18,21,4.9,5,4.8,4.9,4.9,4.8,4.9,2.1
1,1,5,2,2,3,9,45,4.95,4.9,4.9,5,5,4.9,4.9,4.5
0.92,0.8,4,1,2,2,4,3,.,.,.,.,.,.,.,0.3
0.88,0.7,1,1,1,1,29,2,4.0,4.1,3.9,4.2,4.0,3.8,3.9,0.4
1,0.95,8,3,4,5,1,67,4.85,4.9,4.8,4.9,4.9,4.8,4.85,4.1
.,.,2,1,1,1,15,0,.,.,.,.,.,.,.,.
;
run;

*Checking for Missing values, other summary stats;
proc means data=Work.Airbnb
	(KEEP=host_response_rate host_acceptance_rate accommodates
	bathrooms bedrooms beds availability_30 number_of_reviews review_scores_rating
	review_scores_accuracy review_scores_cleanliness review_scores_checkin
	review_scores_communication review_scores_location review_scores_value reviews_per_month)
	N NMISS MIN MAX MEAN MEDIAN STD;
run;

data Work.Airbnb;
  set Work.Airbnb;

  /* Replace missing values in host_response_rate with the mean */
  host_response_rate = coalesce(host_response_rate, 0.97); /* Actual mean */

  /* Replace missing values in host_acceptance_rate with the mean */
  host_acceptance_rate = coalesce(host_acceptance_rate, 0.93); /* Actual mean */

  /* Replace missing values in bedrooms with the mean */
  bedrooms = coalesce(bedrooms, 2.08); /* Actual Mean */

  /* Replace missing values in beds with the mean */
  beds = coalesce(beds, 2.60); /* Actual Mean */

  /* Replace missing values in review_scores_rating with the mean */
  review_scores_rating = coalesce(review_scores_rating, 4.79); /* Actual mean */
run;

*Extracting Percentiles from predictors for setting thresholds;
proc means data=Work.Airbnb (KEEP = accommodates bathrooms bedrooms beds)
	p1 p10 p25 p50 p75 p90 p95 p99;
run;
