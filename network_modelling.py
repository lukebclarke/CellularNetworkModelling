import numpy as np
import math
import random
import matplotlib.pyplot as plt

def expon(mean):
    ###Return an exponential random variate with mean "mean"
    return (-mean * math.log(random.random()))

#MMCC is an MMC model with a max number of C jobs allowed in system
class M_M_C():
    def __init__(self, num_servers, arrival_time, service_time):
        self.C = num_servers
        #Server statuses include extra empty channel included at start (for arrivals)
        self.server_status = [0] * (self.C+1) #All channels idle (0) to start
        self.sim_time = 0
        self.time_last_event = 0
        self.next_event_type = 0 #i = Depart from ith server
        self.time_next_event = [np.inf] * (self.C + 1) #Event types 1 -> C are departures
        self.num_customers = 0
        self.num_servers_idle = self.C

        #Timing Variables
        self.arrival_time = arrival_time
        self.service_time = service_time
        if self.arrival_time != 0:
            self.arrival_rate = 1/arrival_time
        if self.service_time != 0:
            self.service_rate = 1/service_time

        #Determines at what time each event will next occur
        self.time_next_event[0] = self.sim_time + expon(self.arrival_time) #Time of next arrival

    def initialiseMetrics(self):
        self.utilisation = self.arrival_rate / self.service_rate #Traffic intensity
        self.area_server_status = [0] * (self.C + 1)
        self.server_utilisation = [0] * (self.C + 1)
        self.blocked_events = 0

    def timing(self):
        min_time_next_event = np.inf

        #Determine the event type of the next event to occur
        for i in range(len(self.time_next_event)):
            if self.time_next_event[i] <= min_time_next_event:
                min_time_next_event = self.time_next_event[i]
                self.next_event_type = i
        
        #Advance simulation clock
        self.time_last_event = self.sim_time
        self.sim_time = self.time_next_event[self.next_event_type]

    def arrive(self):
        self.num_customers += 1

        #Schedule next arrival
        self.time_next_event[0] = self.sim_time + expon(self.arrival_time)

        #Find idle server
        server_idle = 0
        i = 1
        while (server_idle == 0) and (i <= self.C):
            if self.server_status[i] == 0:
                server_idle = i
            i += 1

        #If there is an idle server
        if server_idle != 0:
            self.server_status[server_idle] = 1
            self.time_next_event[server_idle] = self.sim_time + expon(self.service_time)
            self.num_servers_idle -= 1
        else: #If server busy
            self.blocked_events += 1

    def depart(self, j):
        self.server_status[j] = 0
        self.time_next_event[j] = np.inf
        self.num_servers_idle += 1

    def updateTimeAvgStats(self):
        time_past = self.sim_time - self.time_last_event
        for i in range(1,self.C+1):
            self.area_server_status[i] += time_past * self.server_status[i]

    def report(self):
        blocking_probability = self.blocked_events / self.num_customers
        total_server_utilisation = 0 
        for i in range(1, self.C+1):
            self.server_utilisation[i] = self.area_server_status[i] / self.sim_time
            total_server_utilisation += self.area_server_status[i]
        total_server_utilisation = total_server_utilisation/self.sim_time/self.C

        numerator = self.utilisation**self.C / math.factorial(self.C)
        denominator = sum(self.utilisation**k / math.factorial(k) for k in range(self.C+1))
        theoretical_blocking_prob = numerator / denominator

        return total_server_utilisation, blocking_probability, theoretical_blocking_prob

class M1M2_M_C_Priority(M_M_C):
    def __init__(self, num_servers, arrival_time_1, arrival_time_2, service_time, threshold):
        super().__init__(num_servers, arrival_time_1, service_time)
        #First two events are arrivals
        self.time_next_event = [np.inf] * (self.C + 2) #Event types 2 -> C are departures
        self.server_status = [0] * (self.C+2)

        #Need to have individual arrival times for this version
        self.arrival_time1 = arrival_time_1
        self.arrival_time2 = arrival_time_2
        if self.arrival_time1 != np.inf:
            self.arrival_rate1 = 1/self.arrival_time1
        else:
            self.arrival_rate1 = 0

        if self.arrival_time2 != np.inf:
            self.arrival_rate2 = 1/self.arrival_time2
        else:
            self.arrival_time2 = 0

        self.threshold = threshold

        self.time_next_event[0] = self.sim_time + expon(self.arrival_time1) #Time of next arrival M1
        self.time_next_event[1] = self.sim_time + expon(self.arrival_time2) #Time of next arrival M2

    def initialiseMetrics(self):
        self.M1_loss = 0
        self.M2_loss = 0
        self.M1_arrivals = 0
        self.M2_arrivals = 0

    def arrive(self):
        self.num_customers += 1 #Tracks number of arrivals

        #Schedule next arrivals
        self.time_next_event[0] = self.sim_time + expon(self.arrival_time1)
        self.time_next_event[1] = self.sim_time + expon(self.arrival_time2)

        #Find idle server
        server_idle = 0
        i = 2
        while (server_idle == 0) and (i <= self.C+1):
            if self.server_status[i] == 0:
                server_idle = i
            i += 1

        #Handover arrival
        if self.next_event_type == 0:
            self.M1_arrivals += 1
            if self.num_servers_idle > 0:
                #Accept handover
                self.server_status[server_idle] = 1
                self.time_next_event[server_idle] = self.sim_time + expon(self.service_time)
                self.num_servers_idle -= 1
            else:
                #Block handover
                self.M1_loss += 1

        #New call arrival
        elif self.next_event_type == 1:
            self.M2_arrivals += 1
            if self.num_servers_idle > self.threshold:
                #Accept new call
                self.server_status[server_idle] = 1
                self.time_next_event[server_idle] = self.sim_time + expon(self.service_time)
                self.num_servers_idle -= 1
            else:
                #Block call
                self.M2_loss += 1

        #Only deals with arrival events
        else:
            raise Exception
        
    def report(self):
        if self.M1_arrivals == 0:
            HFP = 0
        else:
            HFP = self.M1_loss / self.M1_arrivals

        if self.M2_arrivals == 0:
            CBP = 0
        else:
            CBP = self.M2_loss / self.M2_arrivals
        
        ABP = CBP + (10 * HFP)

        return HFP, CBP, ABP
    
    def getTheoreticalValues(self):
        if self.arrival_rate1 != 0:
            utilisation = self.arrival_rate1 / self.service_rate
        elif self.arrival_rate2 != 0:
            utilisation = self.arrival_rate2 / self.service_rate
        else:
            utilisation = 0

        numerator = utilisation**self.C / math.factorial(self.C)
        denominator = sum(utilisation**k / math.factorial(k) for k in range(self.C+1))
        theoretical_blocking_prob = numerator / denominator 

        if  self.arrival_rate1 != 0:
            theoretical_blocking_prob = theoretical_blocking_prob#

        return theoretical_blocking_prob

def WirelessCellSimulation():
    #Excercise 1
    C = 16
    service_time = 100
    arrival_time = None
    num_customers_required = 1000 #i.e. how many iterations to run simulation

    #For Exercise 1.2
    server_utilisations = []
    blocking_probabilities = []
    theoretical_blocking_probabilities = []
    arrival_rates = []

    for arrival_rate in np.arange(0.01, 0.101, 0.001):
        #Run multiple times for stochasticitya
        current_server_utilisations = []
        current_blocking_probabilities = []
        current_theoretical_blocking_probabilities = []

        max_rate = 0
        corresponding_blocking_probability = None

        for k in range(1000):
            arrival_time = 1/arrival_rate

            #MMCC Queue has no queue 
            model = M_M_C(C, arrival_time, service_time)
            model.initialiseMetrics()

            while model.num_customers < num_customers_required:
                model.timing() #Determine next event

                model.updateTimeAvgStats()

                if model.next_event_type == 0:
                    model.arrive()
                else:
                    model.depart(model.next_event_type)

            total_server_utilisation, blocking_probability, theoretical_blocking_probability = model.report()  
            
            current_server_utilisations.append(total_server_utilisation)
            current_blocking_probabilities.append(blocking_probability)
            current_theoretical_blocking_probabilities.append(theoretical_blocking_probability)

        #Find averages
        server_utilisations.append(np.mean(current_server_utilisations))
        blocking_probabilities.append(np.mean(current_blocking_probabilities))
        theoretical_blocking_probabilities.append(np.mean(current_theoretical_blocking_probabilities))
        arrival_rates.append(arrival_rate)

    #Exercise 1.1 - Validating Model
    plt.plot(arrival_rates, blocking_probabilities, marker='o', label='Simulation')
    plt.plot(arrival_rates, theoretical_blocking_probabilities, marker='x', linestyle='--', label="Theoretical")
    plt.title("Actual vs Theorised Blocking Probabilities")
    plt.xlabel("Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    #Exercise 1.2
    plt.plot(arrival_rates, server_utilisations)
    plt.title("Server Utilisation per Arrival Rate")
    plt.xlabel("Arrival Rate (calls/sec)")
    plt.ylabel("Server Utilisation")
    plt.grid(True)
    plt.show()

    plt.plot(arrival_rates, blocking_probabilities)
    plt.title("Blocking Probability per Arrival Rate")
    plt.xlabel("Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    #Exercise 1.3
    #For Exercise 1.3
    max_rate = 0
    corresponding_blocking_probability = None
    for i in range(len(blocking_probabilities)):
        if (blocking_probabilities[i] < 0.01) and (arrival_rates[i] > max_rate):
            max_rate = arrival_rates[i]
            corresponding_blocking_probability = blocking_probabilities[i]
    print(f"Maximum arrival rate: {max_rate}")
    print(f"Corresponding Blocking Probability: {corresponding_blocking_probability}")

def RunPriorityModel(C, handover_arrival_time, new_call_arrival_time, service_time, threshold):
    num_customers_required = 1000

    #MMCC has no queue 
    model = M1M2_M_C_Priority(C, handover_arrival_time, new_call_arrival_time,service_time, threshold)
    model.initialiseMetrics()

    while model.num_customers < num_customers_required:
        model.timing() #Determine next event

        if model.next_event_type == 0 or model.next_event_type == 1:
            model.arrive()
        else:
            model.depart(model.next_event_type)

    HFP, CBP, ABP = model.report()  

    return HFP, CBP, ABP, model

#M1+M2/M/C/C System with Priority
#Handover is M1, New Call is M2
def HandoverSimulation():
    C = 16
    threshold = 2
    service_time = 100

    ###Exercise 2.2###
    print("\nRunning exercise 2.2")
    new_call_arrival_rate = 0.1
    handover_arrival_rate = None

    HFPs = []
    CBPs = []
    ABPs = []
    handover_arrival_rates = []
    
    #Iterates through changing handover rate
    for handover_arrival_rate in np.arange(0.01, 0.1, 0.001):
        new_call_arrival_time = 1/new_call_arrival_rate
        handover_arrival_time = 1/handover_arrival_rate
           
        current_HFPs = []
        current_CBPs = []
        current_ABPs = []

        for k in range(1000):
            
            HFP, CBP, ABP, model = RunPriorityModel(C, handover_arrival_time, new_call_arrival_time, service_time, threshold)
            
            current_HFPs.append(HFP)
            current_CBPs.append(CBP)
            current_ABPs.append(ABP)
        
        HFPs.append(np.mean(current_HFPs))
        CBPs.append(np.mean(current_CBPs))
        ABPs.append(np.mean(current_ABPs))
        handover_arrival_rates.append(handover_arrival_rate)

    plt.plot(handover_arrival_rates, HFPs)
    plt.title("Handover Failure Probability per Handover Arrival Rate")
    plt.xlabel("Handover Arrival Rate (calls/sec)")
    plt.ylabel("Failure Probability")
    plt.grid(True)
    plt.show()

    plt.plot(handover_arrival_rates, CBPs)
    plt.title("Call Block Probability per Handover Arrival Rate")
    plt.xlabel("Handover Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    plt.plot(handover_arrival_rates, ABPs)
    plt.title("Aggregated Block Probability per Handover Arrival Rate")
    plt.xlabel("Handover Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    plt.plot(handover_arrival_rates, HFPs, label="Handover Failure Probability (HFP)")
    plt.plot(handover_arrival_rates, CBPs, label="Call Blocking Probability (CBP)")
    plt.plot(handover_arrival_rates, ABPs, label="Aggregated Blocking Probability (ABP)")

    plt.title("Blocking Probabilities vs Handover Arrival Rate")
    plt.xlabel("Handover Arrival Rate (calls/sec)")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.legend()
    plt.show()


    #Exercise 2.2
    corresponding_ABP = None
    corresponding_CBP = None
    corresponding_HFP = None
    max_handover_rate = 0
    for i in range(len(ABPs)):
        if (ABPs[i] < 0.02) and (handover_arrival_rates[i] > max_handover_rate):
            max_handover_rate = handover_arrival_rates[i]
            corresponding_ABP = ABPs[i]
            corresponding_HFP = HFPs[i]
            corresponding_CBP = CBPs[i]

    print(f"Maximum handover rate: {max_handover_rate}")
    print(f"Corresponding Aggregated Blocking Probability: {corresponding_ABP}")
    print(f"Corresponding Call Blocking Probability: {corresponding_CBP}")
    print(f"Corresponding Handover Failure Probability: {corresponding_HFP}")

    ###EXERCISE 2.3###
    print("\nRunning exercise 2.3")
    new_call_arrival_rate = None
    handover_arrival_rate = 0.03

    HFPs = []
    CBPs = []
    ABPs = []
    call_arrival_rates = []
    
    #Iterates through changing handover rate
    for new_call_arrival_rate in np.arange(0.01, 0.1, 0.001):
        new_call_arrival_time = 1/new_call_arrival_rate
        handover_arrival_time = 1/handover_arrival_rate

        current_HFPs = []
        current_CBPs = []
        current_ABPs = []

        for k in range(1000):
            
            HFP, CBP, ABP, model = RunPriorityModel(C, handover_arrival_time, new_call_arrival_time, service_time, threshold)

            current_HFPs.append(HFP)
            current_CBPs.append(CBP)
            current_ABPs.append(ABP)
        
        HFPs.append(np.mean(current_HFPs))
        CBPs.append(np.mean(current_CBPs))
        ABPs.append(np.mean(current_ABPs))
        call_arrival_rates.append(new_call_arrival_rate)

    plt.plot(call_arrival_rates, HFPs)
    plt.title("Handover Failure Probability per New Call Arrival Rate")
    plt.xlabel("Call Arrival Rate (calls/sec)")
    plt.ylabel("Failure Probability")
    plt.grid(True)
    plt.show()

    plt.plot(call_arrival_rates, CBPs)
    plt.title("Call Block Probability per New Call Arrival Rate")
    plt.xlabel("Call Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    plt.plot(call_arrival_rates, ABPs)
    plt.title("Aggregated Block Probability per New Call Arrival Rate")
    plt.xlabel("Call Arrival Rate (calls/sec)")
    plt.ylabel("Blocking Probability")
    plt.grid(True)
    plt.show()

    plt.plot(call_arrival_rates, HFPs, label="Handover Failure Probability (HFP)")
    plt.plot(call_arrival_rates, CBPs, label="Call Blocking Probability (CBP)")
    plt.plot(call_arrival_rates, ABPs, label="Aggregated Blocking Probability (ABP)")

    plt.title("Blocking Probabilities vs New Call Arrival Rate")
    plt.xlabel("New Call Arrival Rate (calls/sec)")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.legend()
    plt.show()


    corresponding_ABP = None
    corresponding_CBP = None
    corresponding_HFP = None
    max_new_call_rate = 0
    for i in range(len(ABPs)):
        if (ABPs[i] < 0.02) and (call_arrival_rates[i] > max_handover_rate):
            max_new_call_rate = call_arrival_rates[i]
            corresponding_ABP = ABPs[i]
            corresponding_HFP = HFPs[i]
            corresponding_CBP = CBPs[i]

    print(f"Maximum new call rate: {max_new_call_rate}")
    print(f"Corresponding Aggregated Blocking Probability: {corresponding_ABP}")
    print(f"Corresponding Call Blocking Probability: {corresponding_CBP}")
    print(f"Corresponding Handover Failure Probability: {corresponding_HFP}")

    ##Exercise 2.1 -- Validation###
    #Tests setting the new call rate to 0 (no new calls)
    print("Validating")
    new_call_arrival_rate = 0
    handover_arrival_rate = None

    HFPs = []
    CBPs = []
    ABPs = []
    handover_arrival_rates = []
    theoretical_ABPs = []
    
    for handover_arrival_rate in np.arange(0.01, 0.1, 0.001):
        new_call_arrival_time = np.inf
        handover_arrival_time = 1/handover_arrival_rate

        current_HFPs = []
        current_CBPs = []
        current_ABPs = []
        current_theoretical_ABPs = []

        for k in range(1000):
            HFP, CBP, ABP, model = RunPriorityModel(C, handover_arrival_time, new_call_arrival_time, service_time, threshold)
            
            current_theoretical_ABPs.append(model.getTheoreticalValues())

            current_HFPs.append(HFP)
            current_CBPs.append(CBP)
            current_ABPs.append(ABP)
        
        HFPs.append(np.mean(current_HFPs))
        CBPs.append(np.mean(current_CBPs))
        ABPs.append(np.mean(current_ABPs))
        theoretical_ABPs.append(np.mean(current_theoretical_ABPs))
        handover_arrival_rates.append(handover_arrival_rate)

    plt.plot(handover_arrival_rates, HFPs, label="Handover Failure Probability (HFP)")
    plt.plot(handover_arrival_rates, CBPs, label="Call Blocking Probability (CBP)")
    plt.plot(handover_arrival_rates, ABPs, label="Aggregated Blocking Probability (ABP)")
    plt.plot(handover_arrival_rates, theoretical_ABPs, label="Theoretical Aggregated Blocking Probability (ABP)", linestyle='--')

    plt.title("Blocking Probabilities vs Handover Arrival Rate")
    plt.xlabel("Handover Arrival Rate (calls/sec)")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    WirelessCellSimulation() #Exercise 1
    HandoverSimulation() #Exercise 2 
