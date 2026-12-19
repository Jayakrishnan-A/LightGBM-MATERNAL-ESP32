#include <Arduino.h>
#include <esp_timer.h>
#include <esp_ota_ops.h>
#include "model.h"
#include "test_data.h"

static double scores[TEST_COUNT];
static uint32_t model_us[TEST_COUNT], pipeline_us[TEST_COUNT];
static volatile double sink;
static volatile double fixedInput[6]={25,130,80,15,98,86};
static double ratio(double a,double b){return b?a/b:NAN;}
static bool included(unsigned i,unsigned g){return g==3 ? testRows[i].group==2 && !testRows[i].overlap : testRows[i].group==g;}
static const char* names[]={"D1_validation","D1_holdout","D2_original","D2_no_overlap"};
static void report(unsigned g){
 unsigned n=0,tn=0,fp=0,fn=0,tp=0,mismatch=0,lo=UINT32_MAX,hi=0;
 uint64_t sum=0,sumPipe=0; double err=0,wins=0;
 for(unsigned i=0;i<TEST_COUNT;i++) if(included(i,g)){
  n++;bool actual=testRows[i].actual!=0,pred=scores[i]>=0.5;
  if(actual){if(pred)tp++;else fn++;}else{if(pred)fp++;else tn++;}
  mismatch+=pred!=(testRows[i].reference>=0.5);
  err=fmax(err,fabs(scores[i]-testRows[i].reference));
  sum+=model_us[i];sumPipe+=pipeline_us[i];if(model_us[i]<lo)lo=model_us[i];if(model_us[i]>hi)hi=model_us[i];
 }
 for(unsigned i=0;i<TEST_COUNT;i++){
  if(!included(i,g)||!testRows[i].actual)continue;
  for(unsigned j=0;j<TEST_COUNT;j++) if(included(j,g)&&!testRows[j].actual){if(scores[i]>scores[j])wins+=1;else if(scores[i]==scores[j])wins+=0.5;}
  if((i&15)==0) yield();
 }
 Serial.printf("METRIC,%u,%s,%u,%.9f,%.9f,%.9f,%.9f,%.9f,%u,%u,%u,%u,%u,%.12g,%.3f,%u,%u,%.3f\n",TREE_COUNT,names[g],n,ratio(tn+tp,n),ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn),ratio(wins,double(tp+fn)*(tn+fp)),tn,fp,fn,tp,mismatch,err,ratio(sum,n),lo,hi,ratio(sumPipe,n));
}
// Repeated identical input, loaded through volatile storage to prevent loop-hoisting.
// Model latency includes tree traversal and sigmoid; no serial output is timed.
static void fixedBenchmark(){
 const unsigned runs=1000; uint64_t sum=0; uint32_t lo=UINT32_MAX,hi=0;
 for(unsigned i=0;i<runs;i++){
  double x[6];for(unsigned j=0;j<6;j++)x[j]=fixedInput[j];
  int64_t a=esp_timer_get_time(); double p=modelProbability(x); sink=p; int64_t b=esp_timer_get_time();
  uint32_t us=uint32_t(b-a);sum+=us;if(us<lo)lo=us;if(us>hi)hi=us;
  if((i&15)==0)yield();
 }
 Serial.printf("FIXED,%u,%u,%.3f,%u,%u\n",TREE_COUNT,runs,ratio(sum,runs),lo,hi);
}
static void benchmark(){
 double warm[6];for(unsigned j=0;j<6;j++)warm[j]=fixedInput[j];sink=modelProbability(warm);
 unsigned before=ESP.getFreeHeap();
 for(unsigned i=0;i<TEST_COUNT;i++){
  double x[6];
  int64_t a=esp_timer_get_time();
  for(unsigned j=0;j<6;j++){double v=testRows[i].x[j];x[j]=isnan(v)?medians[j]:v;}
  int64_t b=esp_timer_get_time();double p=modelProbability(x);sink=p;int64_t c=esp_timer_get_time();
  scores[i]=p;model_us[i]=uint32_t(c-b);pipeline_us[i]=uint32_t(c-a);
  if((i&15)==0)yield();
 }
 Serial.println("# METRIC,trees,dataset,n,accuracy,precision,recall,f1,auc,tn,fp,fn,tp,mismatch,max_score_error,mean_model_us,min_model_us,max_model_us,mean_preprocess_model_us");
 for(unsigned g=0;g<4;g++)report(g);
 Serial.println("# FIXED,trees,runs,mean_us,min_us,max_us");fixedBenchmark();
 const esp_partition_t* app=esp_ota_get_running_partition();
 Serial.println("# MEMORY,trees,model_array_bytes,test_data_bytes,firmware_bytes,app_partition_bytes,flash_bytes,cpu_mhz,heap_before,heap_after,min_heap_since_boot");
 Serial.printf("MEMORY,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",TREE_COUNT,MODEL_ARRAY_BYTES,(unsigned)sizeof(testRows),(unsigned)ESP.getSketchSize(),app?(unsigned)app->size:0,(unsigned)ESP.getFlashChipSize(),(unsigned)ESP.getCpuFreqMHz(),before,(unsigned)ESP.getFreeHeap(),(unsigned)ESP.getMinFreeHeap());
 Serial.println("# SAMPLE,trees,index,group,overlap,actual,prediction,score,reference,model_us,preprocess_model_us");
 for(unsigned i=0;i<TEST_COUNT;i++) Serial.printf("SAMPLE,%u,%u,%u,%u,%u,%u,%.17g,%.17g,%u,%u\n",TREE_COUNT,i,unsigned(testRows[i].group),unsigned(testRows[i].overlap),unsigned(testRows[i].actual),unsigned(scores[i]>=0.5),scores[i],testRows[i].reference,model_us[i],pipeline_us[i]);
 Serial.println("BENCHMARK_COMPLETE");
}
void setup(){Serial.begin(115200);delay(1500);Serial.printf("ESP32 research benchmark: %u trees. Send TEST to repeat.\n",TREE_COUNT);benchmark();}
void loop(){if(Serial.available()){String cmd=Serial.readStringUntil('\n');cmd.trim();if(cmd.equalsIgnoreCase("TEST"))benchmark();}delay(5);}
