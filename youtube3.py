import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from community import community_louvain
from sklearn.cluster import SpectralClustering
from networkx.algorithms.community import girvan_newman
from networkx.algorithms.community.quality import modularity
from collections import defaultdict
import re

def create_comment_network(df):
    """
    Create a directed graph from comment/reply data
    Nodes: Comment authors
    Edges: Direction from parent comment to reply (A -> B means B replied to A)
    """
    G = nx.DiGraph()
    
    # Add all commenters as nodes
    for author in df['Author'].unique():
        if pd.notna(author):  # Handle NaN authors
            G.add_node(author)
    
    # Create edges for reply relationships
    for _, row in df.iterrows():
        if pd.notna(row['Parent Comment ID']):
            parent_comment = df[df['Comment ID'] == row['Parent Comment ID']]
            if not parent_comment.empty:
                parent_author = parent_comment.iloc[0]['Author']
                child_author = row['Author']
                if pd.notna(parent_author) and pd.notna(child_author):
                    G.add_edge(parent_author, child_author)
    
    return G

def apply_louvain(G):
    """Apply Louvain community detection"""
    undirected_G = G.to_undirected()
    partition = community_louvain.best_partition(undirected_G)
    return partition, modularity(undirected_G, communities_from_partition(partition))

def apply_spectral(G, n_communities):
    """Apply Spectral Clustering"""
    undirected_G = G.to_undirected()
    adj_matrix = nx.to_numpy_array(undirected_G)
    
    # Handle small networks
    n_communities = min(n_communities, len(undirected_G.nodes())-1)
    
    spectral = SpectralClustering(
        n_clusters=n_communities,
        affinity='precomputed',
        assign_labels='discretize',
        random_state=42
    )
    labels = spectral.fit_predict(adj_matrix)
    
    partition = {node: label for node, label in zip(undirected_G.nodes(), labels)}
    return partition, modularity(undirected_G, communities_from_partition(partition))

def apply_girvan_newman(G):
    """Apply Girvan-Newman method"""
    undirected_G = G.to_undirected()
    comp = girvan_newman(undirected_G)
    
    # Get first level of communities
    communities = next(comp)
    partition = {}
    for i, comm in enumerate(communities):
        for node in comm:
            partition[node] = i
    
    return partition, modularity(undirected_G, communities)

def communities_from_partition(partition):
    """Convert partition dictionary to list of communities"""
    comm_dict = defaultdict(list)
    for node, comm_id in partition.items():
        comm_dict[comm_id].append(node)
    return list(comm_dict.values())

def clean_text(text):
    """Basic text cleaning function"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text

def compare_community_detection(G):
    """Compare different community detection methods"""
    results = {}
    
    # Louvain method
    louvain_partition, louvain_modularity = apply_louvain(G)
    results['Louvain'] = {
        'partition': louvain_partition,
        'modularity': louvain_modularity,
        'n_communities': len(set(louvain_partition.values()))
    }
    
    # Estimate number of communities for Spectral Clustering
    n_communities = results['Louvain']['n_communities']
    
    # Spectral Clustering
    try:
        spectral_partition, spectral_modularity = apply_spectral(G, n_communities)
        results['Spectral'] = {
            'partition': spectral_partition,
            'modularity': spectral_modularity,
            'n_communities': len(set(spectral_partition.values()))
        }
    except Exception as e:
        print(f"Spectral Clustering failed: {str(e)}")
    
    # Girvan-Newman
    try:
        gn_partition, gn_modularity = apply_girvan_newman(G)
        results['Girvan-Newman'] = {
            'partition': gn_partition,
            'modularity': gn_modularity,
            'n_communities': len(set(gn_partition.values()))
        }
    except Exception as e:
        print(f"Girvan-Newman failed: {str(e)}")
    
    return results

def visualize_communities(G, results):
    """Visualize communities from different algorithms"""
    undirected_G = G.to_undirected()
    pos = nx.spring_layout(undirected_G, k=0.15, seed=42)
    
    fig, axes = plt.subplots(1, len(results), figsize=(20, 6))
    if len(results) == 1:
        axes = [axes]
    
    for (method, data), ax in zip(results.items(), axes):
        partition = data['partition']
        n_communities = data['n_communities']
        modularity_score = data['modularity']
        
        # Create colormap
        cmap = plt.cm.get_cmap('viridis', max(partition.values()) + 1)
        
        # Draw nodes with community colors
        nx.draw_networkx_nodes(
            undirected_G, pos,
            node_size=50,
            node_color=[partition[node] for node in undirected_G.nodes()],
            cmap=cmap,
            ax=ax
        )
        
        # Draw edges
        nx.draw_networkx_edges(
            undirected_G, pos,
            alpha=0.1,
            width=0.5,
            ax=ax
        )
        
        ax.set_title(f"{method}\nCommunities: {n_communities} | Modularity: {modularity_score:.3f}")
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def analyze_community_content(df, partition, method_name):
    """Analyze content of communities"""
    # Add community info to DataFrame
    df['Community'] = df['Author'].map(partition)
    
    # Clean text data
    df['Cleaned_Text'] = df['Text'].apply(clean_text)
    
    # Analyze top words per community
    community_analysis = {}
    for comm_id in set(partition.values()):
        comm_comments = df[df['Community'] == comm_id]['Cleaned_Text']
        if len(comm_comments) > 0:
            # Word frequency analysis
            all_text = ' '.join(comm_comments)
            words = pd.Series(all_text.split()).value_counts().head(10)
            community_analysis[comm_id] = {
                'size': len(comm_comments),
                'top_words': list(words.index)
            }
    
    # Save to Excel
    analysis_df = pd.DataFrame.from_dict(community_analysis, orient='index')
    analysis_df.to_excel(f'community_analysis_{method_name.lower()}.xlsx')
    
    return analysis_df

def main():
    # Load your YouTube comments data
    try:
        df = pd.read_excel('youtube_video_data.xlsx', sheet_name='All Comments')
    except FileNotFoundError:
        print("Error: Could not find 'youtube_video_data.xlsx'")
        print("Please run the YouTube data fetcher first to generate this file.")
        return
    
    # Clean data
    df = df.dropna(subset=['Author'])  # Remove rows with no author
    
    # Create the comment network
    print("Creating comment network...")
    G = create_comment_network(df)
    print(f"Network created with {len(G.nodes())} nodes and {len(G.edges())} edges")
    
    # Compare community detection methods
    print("\nComparing community detection algorithms...")
    results = compare_community_detection(G)
    
    # Print comparison results
    print("\nCommunity Detection Results Comparison:")
    for method, data in results.items():
        print(f"\n{method}:")
        print(f"- Modularity: {data['modularity']:.4f}")
        print(f"- Number of communities: {data['n_communities']}")
    
    # Visualize communities
    print("\nGenerating visualizations...")
    fig = visualize_communities(G, results)
    fig.savefig('community_detection_comparison.png', dpi=300, bbox_inches='tight')
    
    # Analyze community content for the best method
    best_method = max(results.items(), key=lambda x: x[1]['modularity'])
    print(f"\nBest method: {best_method[0]} with modularity {best_method[1]['modularity']:.4f}")
    
    print("Analyzing community content...")
    community_analysis = analyze_community_content(
        df.copy(),
        best_method[1]['partition'],
        best_method[0]
    )
    
    print("\nAnalysis complete. Results saved to:")
    print("- community_detection_comparison.png")
    for method in results.keys():
        print(f"- community_analysis_{method.lower()}.xlsx")

if __name__ == "__main__":
    main()