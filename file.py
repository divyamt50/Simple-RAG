with open('catfact.txt', 'r') as file:
    dataset = file.readlines()
    print(f"Number of entries = {len(dataset)}")