
def find_pokerhand(hand):
    ranks = []
    suits = []
    possibleRanks = [];
    for card in hand:
        if len(card) == 2:
            if "A" == card[0]:
                ranks.append(14)
            elif "K" == card[0]:
                ranks.append(13)
            elif "Q" == card[0]:
                ranks.append(12)
            elif "J" == card[0]:
                ranks.append(11)
            else:
                ranks.append(int(card[0]))
            suits.append(card[1])
        else:
            ranks.append(int(card[0:2]))
            suits.append(card[2])
    if not possibleRanks:
        possibleRanks.append(1)
    ranks.sort()
    #Flush
    if (suits.count(suits[0]) == 5):
        if 14 in ranks and 13 in ranks and 12 in ranks and 11 in ranks and 10 in ranks:
            possibleRanks.append(10)
        elif(ranks[i] == ranks[len(ranks) - 1] + 1 for i in range(1, len(ranks))):
            possibleRanks.append(9)
        else:
            possibleRanks.append(6)

    #Straight
    print(ranks)
    #if all(ranks[i] == ranks[len(ranks) - 1] + 1 for i in range (len(ranks), 1)):
        #possibleRanks.append(5)
    straight = False
    for i in range (0, len(ranks)-1):
        if ranks[i] + 1 == ranks[i+1]:
            straight = True

        else:
            straight = False
            break
    if straight:
        possibleRanks.append(5)
    #Four of a Kind
    Unqiuesuits = list(set(ranks))

    if len(Unqiuesuits) == 2:
        for val in Unqiuesuits:
            if (ranks.count(val) == 4):
                possibleRanks.append(8)
            elif(ranks.count(val) == 3):
                possibleRanks.append(7)
    if len(Unqiuesuits) == 3:
        for val in Unqiuesuits:
            if ranks.count(val) == 2:
                possibleRanks.append(3)
            if ranks.count(val) == 3:
                possibleRanks.append(4)
    if len(Unqiuesuits) == 4:
        possibleRanks.append(2)
    rankname = {10: "Royal Flush", 9: "Straight Flush", 8:"Four of a kind", 7:"Full House",
                6: "Flush", 5:"Straight", 4:"Three of a kind", 3:"Two Pair", 2:"Pair", 1:"High Card"}
    output = rankname[max(possibleRanks)]
    print(hand, output)
    print(possibleRanks)
    return output

if __name__ == '__main__':
    find_pokerhand(["KH", "AH", "QH", "JH", "10H"])  # Royal Flush
    find_pokerhand(["QC", "JC", "10C", "9C", "8C"])  # Straight Flush
    find_pokerhand(["5C", "5S", "5H", "5D", "QH"])  # Four of a Kind
    find_pokerhand(["2H", "2D", "2S", "10H", "10C"])  # Full House
    find_pokerhand(["2D", "KD", "7D", "6D", "5D"])  # Flush
    find_pokerhand(["JC", "10H", "9C", "8C", "7D"])  # Straight
    find_pokerhand(["10H", "10C", "10D", "2D", "5S"])  # Three of a Kind
    find_pokerhand(["KD", "KH", "5C", "5S", "6D"])  # Two Pair
    find_pokerhand(["2D", "2S", "9C", "KD", "10C"])  # Pair
    find_pokerhand(["KD", "5H", "2D", "10C", "JH"])  # High Card
