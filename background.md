## What is it?
I'm applying for a mentorship role. I'm doing a short presentation on Ensemble machine learning models for classification. The idea is to give the audience an overview of what ensembling is, how it came about, how it is used. I have around 5 minutes of speaking time and 5-6 slides to talk about. I am going to use a fictitious dataset to demonstrate how to use ensembling. I'll use storytelling to get the audience engaged. 


## My approach 
Here's what I have planned: 

### The assumptions

Suppose you are a smart data scientist working for a top insurance company. Now insurance companies make money by charging a premium to every user and delivering a payout to a small number of users that are affected by an event that they bought insurance. For example, a medical emergency in the case of medical insurance or a damage to property in case of housing insurance or a damage to the vehicle in case of automobile insurance.

Let's say or in your company offers travel insurance and they have to make payments for events like canceled flights, lost or broken baggage, emergency hospital visits and deaths due to accidents etc. 


From an insurance company's perspective, not all users are made equal. Some users are more likely to end up with a claim than others. To hedge their profits, insurance companies assess the likelihood of each user being a claimant and charge a premium that increases with this likelihood. 



You are tasked with predicting if a user is likely to need hospital care claim during their travel. You have tons of historical data. Let's assume you have the following columns:

- age: Age
- sex: Gender
- destination: Country of visit
- length: Duration of visit
- air: whether journey includes air-travel 
- land: whether journey included train/car travel
- sea: weather ferry/ship rides will be undertaken
- health: A health score summarizing the overall health of the passenger
- claim: Whether a claim was made


You may tens of thousands of such rows. All you need to do is to correctly predict the claim column based on values in the other columns. 

It's fair to assume that the data is represented with numbers, so some of the binary columns, like sex, and travel modes are 0 or 1 and the other columns are real numbers except destination, which is an integer

For a data scientist this is the quintessential case of classification. 

### Well Known Alternatives
Now there are tons of techniques to build a classification model of this sort. One of the common techniques that you might know about is classification via regression. You come up with a formula for the target column in terms of the predictors, something like this:

claim_likely = w0 * age + w1 * sex + w2 * destination + w3 * air + w4 * land + w5 * sea
               + w6 * health 

claim = 1 if sigmoid(claim_likley) > 0.5
      = 0 otherwise

You then substitute values from each row into the formula. 

You get tens of thousands of equations that look like this:

claim_likely_1 = w0 * 35 + w1 * 1 + w2 * 166 + w3 * 1 + w4 * 0 + w5 * 0 + w6 * 0.8
claim_1 = sigmoid(claim_likley_1)

claim_likely_2 = w0 * 28 + w1 * 0 + w2 * 137 + w3 * 1 + w4 * 0 + w5 * 0 + w6 * 0.9
claim_2 = sigmoid(claim_likely_2)

You then estimate w0, w1, ... w6 using some kind of optimization, typically a so called machine learning algorithm. 

One of the challenges with this approach is coming up with the right formula, for example squaring the health score might give better results:

claim_likely = w0 * age + w1 * sex + w2 * destination + w3 * air + w4 * land + w5 * sea
               + w6 * health^2 

claim = 1 if sigmoid(claim_likley) > 0.5
      = 0 otherwise


Another challenge is to estimate w0 ... w6 that are not too specific to the historical data. Since the whole point is to find a formula whose accuracy can be measured on known claim outcomes but that can also predict well in the future. That is we do not want to overfit to known data and then generalize poorly to unseen data. 


### Ensembling Basics
We're not gonna go into details of this since our focus is an alternative method for estimating w0 through w6. It's more intuitive. It's almost what you might do if you knew nothing about statistics and machine learning. 


Let's say you scanned the rows and noticed that male passengers were slightly more likely to make a claim. You can work out a simple formula:

score_sex  = 0.53 if male
           = 0.49 if female


but then you notice another trend with age:

score_age = 0.61 if age > 70
          = 0.44 if age <= 70


and, when you dug in deeper, there was another trend within the lower age bracket:

score_age' = 0.71 if age <= 5
           = 0.23 if 5 < age <= 70


and you may go on and find a thousand such rules and sub-rules from the data. 

You can then sum up the weighted score and get a final prediction.


Each rule by itself is a simple and likely to have poor accuracy on unseen data. Surprisingly though, by combining the rules, can yield very accurate and generalizable classification. 

This idea of combining predictors/classifiers is what we call ensembling. The word ensemble comes from tailoring where it means a collection of items like a shirt, trouser, coat, hat and shoes that make up a well-coordinated attire. 


### Going Concrete

The simple rules are called weak learners and the combination is an ensemble

**How are weak learners built?**
- For binary predictors, by simple calculating the corresponding probabilities. For example, the gender factor is 

score_sex = (# claims for males) / (# males in dataset) if male
          = (# claims for females) / (# females in dataset) if female


- For real valued columns like age, different threshold are tried and the one with the best separation is used

score_age_threshold_10 
        = (# claimant with age > 10)/(# of dataset rows with age > 10), if age > 10
        = (# claimant with age <= 10)/(# of dataset rows with age <= 10), if age <= 10

score_age_threshold_35 
        = (# claimant with age > 35)/(# of dataset rows with age > 35), if age > 35
        = (# claimant with age <= 35)/(# of dataset rows with age <= 35), if age <= 35


score_age_threshold_70 
        = (# claimant with age > 70)/(# of dataset rows with age > 70), if age > 70
        = (# claimant with age <= 70)/(# of dataset rows with age <= 70), if age <= 70

score_age = best_of(score_age_threshold_10 ,score_age_threshold_35, score_age_threshold_70)


#### The Bootstrapping and Aggregation Method

- Bootstrapping: Large number of weak learners, each trained on a subset of rows to reduce overfitting
- Aggregation: Final classification is based on average of scores

score = score 


#### The Boosting Method

- Weak learners are learned for each column: L_age, L_sex...
- Weak learners are compared to find the one that yields the best separation/lowest impurity. The best learner is selected, say L_age. 
- Rows correctly classified by L_age are assigned a lower weight
- Rows misclassified by L_age are assigned a higher weight
- The process is repeated until a pre-determined number of iterations or the maximum number of learners is reached. 
- The overall score is calculate by weighing the learners according to their performance


### Example
TBD





