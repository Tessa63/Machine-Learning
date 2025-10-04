fname=["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]
tname=y.unique().tolist()
dot_data=export_graphviz(df_model,feature_names=fname,class_names=tname,filled=True,rounded=True)
graph=graphviz.Source(dot_data)
graph.render("iris_decision_tree",view=True, format='png')
print('\nDecision tree visualization saved as \'iris_decision_tree.png')

Image(graph.pipe(format='png'))