# Import the necessary packages
import numpy as np
import cv2
import streamlit as st
import base64
import os
from PIL import Image
from io import BytesIO
from streamlit_option_menu import option_menu

def colorizer(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    prototxt = r"C:\Users\HP\OneDrive\Documents\Colorizer-master\models\models_colorization_deploy_v2.prototxt"
    model = r"C:\Users\HP\OneDrive\Documents\Colorizer-master\models\colorization_release_v2.caffemodel"
    points = r"C:\Users\HP\OneDrive\Documents\Colorizer-master\models\pts_in_hull.npy"
    
    net = cv2.dnn.readNetFromCaffe(prototxt, model)
    pts = np.load(points)
    
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
    
    scaled = img.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_RGB2LAB)
    
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50
    
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    
    ab = cv2.resize(ab, (img.shape[1], img.shape[0]))
    
    L = cv2.split(lab)[0]
    colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2RGB)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")
    
    return colorized

def apply_filter(img, filter_type):
    if filter_type == "Sepia":
        img = cv2.transform(img, np.matrix([[0.393, 0.769, 0.189],
                                            [0.349, 0.686, 0.168],
                                            [0.272, 0.534, 0.131]]))
    elif filter_type == "Grayscale":
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif filter_type == "Invert":
        img = cv2.bitwise_not(img)
    elif filter_type == "Blur":
        img = cv2.GaussianBlur(img, (15, 15), 0)
    elif filter_type == "Sharpen":
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        img = cv2.filter2D(img, -1, kernel)
    elif filter_type == "Emboss":
        kernel = np.array([[2, 0, 0],
                           [0, -1, 0],
                           [0, 0, -1]])
        img = cv2.filter2D(img, -1, kernel) + 128
    elif filter_type == "Edge Detection":
        img = cv2.Canny(img, 100, 200)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    return np.clip(img, 0, 255).astype(np.uint8)

# Streamlit App
st.set_page_config(page_title="Image Colorizer", page_icon="🎨", layout="wide", initial_sidebar_state="expanded")


# Custom CSS for styling, including background color
st.markdown("""
    <style>
        body {
            background-color: #e6f7ff;
        }
        .css-1d391kg {
            background-color: #ffffff;
            border: 1px solid #e6e9ef;
            border-radius: 8px;
            padding: 10px;
        }
        .css-18ni7ap {
            font-size: 20px;
            font-weight: bold;
            color: #333333;
        }
        .css-10trblm {
            font-size: 18px;
            font-weight: normal;
            color: #666666;
        }
        .css-1oe3rdr {
            font-size: 16px;
            color: #333333;
        }
        .st-dp {
            padding: 20px;
        }
        .container {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-around;
        }
        .inner-div {
            flex: 1 1 30%;
            height: 200px;  /* Adjusted height to accommodate the image */
            border: 1px solid #cccccc;
            border-radius: 8px;
            padding: 20px;
            margin: 10px;
            background-color: #ffffff;
            box-shadow: 2px 2px 8px rgba(0, 0, 0, 0.1);
            transition: all 0.3s ease;
        }
        .inner-div p span{
            font-weight: bold;
            font-size:16px;
        }
        .inner-div:hover {
            background-color: #eb5e34;
            color: #ffffff;
        }
        .upload-button{
            padding:10px 20px;
            width:25%;
            font-size:20px;
            display:flex;
            justify-content:center;
            align-item:center;
            background-color:#eb5e34;
            color:#ffffff;
            border:2px solid #eb5e34;
            border-radius:10px;
            margin-top:50px;
            margin-bottom:25px;
            margin-left:34.5%;
            transition:All 0.3s ease-in;
        }
        .upload-button:hover{
            background-color:#ffffff;
            color:#000000;
            border:2px solid #000000;
        }
    </style>
""", unsafe_allow_html=True)

# Navbar using streamlit-option-menu
selected = option_menu(
    menu_title=None,  
    options=["Home", "Upload", "About"],  
    icons=["house", "cloud-upload", "info-circle"],  
    menu_icon="cast",  
    default_index=0,  
    orientation="horizontal",
)

# Add session state to handle the navigation from the button
if 'page' not in st.session_state:
    st.session_state.page = 'Home'

if selected == "Home":
    st.session_state.page = 'Home'
elif selected == "Upload":
    st.session_state.page = 'Upload'
elif selected == "About":
    st.session_state.page = 'About'

if st.session_state.page == 'Home':
    st.markdown("""
        <style>
            .home-title {
                font-size: 36px;
                font-weight: bold;
                color: #eb5e34;
                text-align: center;
                margin-bottom: 20px;
            }
            .home-subtitle {
                font-size: 24px;
                color: #333333;
                text-align: center;
                margin-bottom:10px;
            }
            .home-subtitle-msg{
                display:flex;
                justify-content:center;
                align-item:center;
                gap:3px ;
            }
            .link-to-dwn{
                text-decoration:none;
                color:#21c9eb;
            }
            .separator {
                margin-top: 40px;
                margin-bottom: 40px;
                border-top: 2px solid #cccccc;
            }
            .head-start{
                display:flex;
                gap:20px;
                margin-bottom:20px;
                padding-left:15px;
                background-color:#e8e7e3;
            }
            .message{
                width:45%;
            }
            .message h3{
                font-size:25px;
            }
            .message p{
                font-size:16px;
            }
            .head-image{
                display:flex;
                gap:15px;
            }
            .head-image img{
                height:280px;
                width:350px;
            }
            .image-text{
                width:35%;
                padding:20px;
                margin:30px;
                font-size:20px;
            }
            .image-text span{
                font-weight:bold;
                font-size:25px;
                color: #eb5e34;
            }
            .demo-text{
                width:100%;
                display:flex;
                justify-content:center;
                font-size:23px;
                color:#eb5e34;
                margin-bottom:20px;
            }
            .image-row {
                display: flex;
                justify-content: center;
                gap: 20px;
                margin-top: 20px;
                margin-bottom: 20px;
            }
            .image-row img {
                width: 30%;
                height:250px;
                border-radius: 8px;
            }
            .head2-msg{
                display:flex;
                flex-direction:column;
                gap:20px;
                justify-content:center;
                align-item:center;
                margin-top:15px;
                margin-bottom:25px;
            }
            .head2-text{
                display:flex;
                flex-direction:column;
                gap:20px;
            }
            .head2-image{
                display:flex;
                gap:20px;
            }
            .head2-image1{
                display:flex;
                flex-direction:column;
                border-radius:5px;
                border:2px solid #e8e7e3;
            }
            .head2-image2{
               display:flex;
               flex-direction:column;
               border-radius:5px;
               border:2px solid #e8e7e3; 
            }
            .head2-image1-img{
                display:flex;

            }
            .head2-image2-img{
                display:flex;
            }
            .head2-image1-img img{
                height:280px;
                width:350px;
            }
            .head2-image2-img img{
                height:280px;
                width:350px;
            }
            .head2-image1-text{
                padding:15px;
            }
            .head2-image2-text{
                padding:15px;
            }
            .head3-msg-img{
                display:flex;
                gap:40px;
                margin-top:25px;
                background-color:#e8e7e3;

            }
            .head3-msg{
                width:30%;
                height:300px;
                display:flex;
                flex-direction:column;
                gap:20px;
                margin-top:25px;
                justify-content:ceter;
                align-item:center;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 class='home-title'>Welcome to Image <span>Chromatic Recollection</span></h1>", unsafe_allow_html=True)
    st.markdown("""
            <style>
                
            </style>
            <h2 class='home-subtitle'>Use the navigation bar to <strong>upload</strong> and <strong>colorize</strong> your black & white images.</h2>
            <div class='home-subtitle-msg'>
                <p>No image ?</p>
                <a href="https://www.pexels.com/search/black-and-white/" class='link-to-dwn' target="_blank">Click Here </a>
                <p>to Download</p>
            </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='separator'></div>", unsafe_allow_html=True)
    st.markdown("""
       <div class='head-start'>
          <div class='message'>
             <h3>How to Colorize a Black and White Photo</h3>
          <div class='msg-info'>
            <p>1.Upload Photo: Upload your black and white photo to the AI colorization tool.</p>
            <p>2.Automated Colorization: The AI will automatically analyze and apply colors to your photo in one click.</p>
            <p>3.Review and Adjust: Review the colorized BW photo, and we offer options to tweak the results, like adjusting saturation or applying filters.</p>
            <p>4.Download or Save: Once satisfied, you can download or save the colorized photo.</p>
          </div>
          </div>
          <div class='head-image'>
          <img src="https://imgv3.fotor.com/images/slider-image/Colorize-old-landscape-photos-1.jpg" alt="Image 1">
          <img src="https://imgv3.fotor.com/images/slider-image/Colorize-old-landscape-photos-2.jpg" alt="Image 2">
          </div>
       </div>
       <div class='head2-msg'>
          <div class='head2-text'>
            <h2>Let's see the results for colorize black and white photo</h2>
            <p>Fotor allows your colorize images of various types, from the family old photos to the black and white celebrity photos. 
            With less than three seconds, those precious memories will be vibrant and alive in our online photo colorizer!</p>
          </div>
          <div class='head2-image'>
             <div class='head2-image1'>
                <div class='head2-image1-img'>
                    <img src="https://imgv3.fotor.com/images/slider-image/Colorize-peoples-photo-1.jpg" alt="Image 1">
                    <img src="https://imgv3.fotor.com/images/slider-image/Colorize-peoples-photo-2.jpg" alt="Image 2">
                </div>
                <div class='head2-image1-text'>
                <h4>Colorize:Breathe Color into Old Photos Effortlessly</h4>
                <p>We do more than just add hues ; we rejuvenate old photos,repair damage,and restore faded details,enhancing their quality to make 
                them appear as if captured just yesterday. </p>
                </div>
             </div>
             <div class='head2-image2'>
                 <div class='head2-image2-img'>
                    <img src="https://imgv3.fotor.com/images/slider-image/Add-color-to-black-and-white-photo-of-still-life-1.jpg" alt="Image 1">
                    <img src="https://imgv3.fotor.com/images/slider-image/Add-color-to-black-and-white-photo-of-still-life-2.jpg" alt="Image 2">
                </div>
                <div class='head2-image2-text'>
                 <h4>Colorize Photos to Make History Come Alive </h4>
                 <p>If you are curious about how amazing and marvelous the history is , try photo colorizer to magically add color to black and 
                 white photos that witness you want to colorize clasic movie screenshots, historical figures or black and white photos of landscape
                 and building , we have you covered.</p>
                </div>
             </div>
          </div>
       </div>
       <div class='head3-msg-img'>
          <div class='head3-image'>
              <img src="https://cfcdn.apowersoft.info/astro/picwish/_astro/scene-3.1668434f.png" alt="Image 1">
          </div>
          <div class='head3-msg'>
            <h3>Free and useful photo colorizer</h3>
            <p>This photo colorizer online is completely free to use with no limitations, 
            you can turn your black and white photos into color photos in seconds without any skills.</p>
          </div>
       </div>
     """,unsafe_allow_html=True)

     # Display the video with custom styling
    video_file_path = "demo1.mp4"  
    video_file = open(video_file_path, "rb")
    video_bytes = video_file.read()
    video_file.close()
    
    video_base64 = base64.b64encode(video_bytes).decode("utf-8")
    video_html = f"""
    <style>
    .video-container {{
        display: flex;
        justify-content: center;
        align-items: center;
        margin-top: 40px;
        margin-bottom: 20px;
    }}
    .video-container video {{
        width: 60%;
        height:400px;
        border: 5px solid #e6e9ef;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }}
    </style>
    <div class="video-container">
        <video controls>
            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
            Your browser does not support the video tag.
        </video>
    </div>
    """
    st.markdown(video_html, unsafe_allow_html=True)
    st.markdown("""
        <div class='demo-text'>Check out the Black and white image conversion tool demo here</div>
        <div class="image-row">
            <img src="https://play-lh.googleusercontent.com/Cf5UqV0NIzM2tNUVaGtkXcLkvdQrS0xVDYYfAndLm-vJLbf54O534gE5wogoEHQ2q7jP=w526-h296-rw" alt="Image 1">
            <img src="https://play-lh.googleusercontent.com/8klb7Fi-YqPet-mohT1dhByPTsGmg98YlNd4ofQeyITF7650YWhxfTez9qsZe1pQqH0=w526-h296-rw" alt="Image 2">
        </div>
    """, unsafe_allow_html=True)
    st.markdown("""
       <div class=demo-text>What you do?</div>
        <div class="container">
            <div class="inner-div">
                <p><span>Color photo to B&W image:</span> Free tool to convert your color photo to black and white image. Upload your color photo in this tool, preview it, then click Convert to black and white button. Once process done, tool will preview your black and white image along with download button. Tool will support jpg, png and gif image formats.</p>
            </div>
            <div class="inner-div">
                <p><span>What is black and white image?</span> Black-and-white images are not usually starkly contrasted black and white. They combine black and white in a continuum producing a range of shades of gray. Our tool also uses shades of gray to make black and white images. Please read further about B&W image here.</p>
            </div>
            <div class="inner-div">
                <p><span>Free to use:</span> Black and white converter is completely free to use and it is a full version, no hidden payments, no sign up required, no demo versions and no other limitations. You can convert any number of color photos to black and white without any restriction.</p>
            </div>
            <div class="inner-div">
                <p><span>Data security:</span> We are using client-side scripts to process the image, so your images are not moved anywhere away from your computer. All the processes are carried out in the web browser, so no one can access your images, except you.</p>
            </div>
            <div class="inner-div">
                <p><span>Required skills:</span> No special skills are required to convert a color photo to a black and white image using this tool. You just need to upload images in the tool, then click Convert to Black and White button to change image colors to black and white.</p>
            </div>
            <div class="inner-div">
                <p><span>Download option:</span> Yes, it's easy to download your black and white image in a click. Once image colors are converted to B&W, the download button should be enabled at the bottom of the preview container. Just click the download button to save the converted black and white image to your device.</p>
            </div>
        </div>
        <div class="upload-button">Go to Upload Section </div>
    """, unsafe_allow_html=True)

elif st.session_state.page == "Upload":
    st.sidebar.header("Upload Image")
    file = st.sidebar.file_uploader("Choose a black & white image", type=["jpg", "png"])

    st.title("Colorize Your Black & White Images")
    st.write("Upload a black & white image to get a colorized version.")
    st.markdown(""" 
    <style>
      .link-dwn{
        padding:10px 20px;
        text-decoration:none;
        color:#ffffff;
        background-color:#e7f702;
        border-radius:10px;
        trasition:All 0.3s ease-in;
      }
    </style>
    <a href="https://www.pexels.com/search/black-and-white/" class='link-dwn' target="_blank">Download image </a>
    """,unsafe_allow_html=True)

    if file is None:
        st.text("Please upload an image file to proceed.")
    else:
        image = Image.open(file)
        img = np.array(image)

        st.subheader("Original Image")
        st.image(image, use_column_width=True)

        with st.spinner("Colorizing..."):
            color = colorizer(img)
        
        st.subheader("Colorized Image")
        st.image(color, use_column_width=True)

        # Filter Options
        st.sidebar.subheader("Apply Filters")
        filter_type = st.sidebar.radio("Choose a filter", ["None", "Sepia", "Grayscale", "Invert", "Blur", "Sharpen", "Emboss", "Edge Detection"])
        if filter_type != "None":
            color = apply_filter(color, filter_type)
            st.subheader(f"Colorized Image with {filter_type} Filter")
            st.image(color, use_column_width=True)

        # Brightness and Contrast Adjustments
        st.sidebar.subheader("Adjustments")
        brightness = st.sidebar.slider("Brightness", 0.5, 1.5, 1.0)
        contrast = st.sidebar.slider("Contrast", 0.5, 1.5, 1.0)
        color_adjusted = cv2.convertScaleAbs(color, alpha=contrast, beta=brightness*50)
        st.subheader("Adjusted Image")
        st.image(color_adjusted, use_column_width=True)

        # Download Buttons
        st.sidebar.subheader("Download Images")
        buf_color = BytesIO()
        Image.fromarray(color).save(buf_color, format="PNG")
    
        byte_color = buf_color.getvalue()
        st.sidebar.download_button(
            label="Download Colorized Image",
            data=byte_color,
            file_name="colorized_image.png",
            mime="image/png"
        )

        buf_adj = BytesIO()
        Image.fromarray(color_adjusted).save(buf_adj, format="PNG")
        byte_adj = buf_adj.getvalue()
        st.sidebar.download_button(
            label="Download Adjusted Image",
            data=byte_adj,
            file_name="adjusted_colorized_image.png",
            mime="image/png"
        )

elif st.session_state.page == "About":
    st.title("About")
    st.write("This is a Streamlit web application for colorizing black and white images.")
    st.write("It uses deep learning techniques to automatically add color to grayscale images.")
    st.write("Developed by B8 Group.")

# Add a footer
st.markdown("""
<style>
   .footer{
     background-color:#383837;
     color:#ffffff;
     padding:30px;
   }
   .footer1{
      display:flex;
      justify-content: space-evenly;
      margin-top:50px
      margin-bottom:40px
   }
   .footer2{
    display:flex;
    justify-content:center;
    margin-top:20px;
   }
</style>

<div class='footer'>
   <div class='footer1'>
      <div class='common'>
       <p class='common-head'>Company</p>
       <p>About Us</p>
       <p>Privacy Policy</p>
       <p>Terms of Service</p>
       <p>Contact Us</p>
      </div>
     <div class='common'>
       <p class='common-head'>Support</p>
       <p>Help Center</p>
       <p>Blog & Tutorial</p>
       <p>Pricing</p>
       <p>Product Updates</p>
     </div>
     <div class='common'>
       <p class='common-head'>Platforms</p>
       <p> for Windows</p>
     </div>
     <div class='common'>
       <p class='common-head'>Resource</p>
       <p>White Background</p>
       <p>Black Background</p>
       <p>Aesthetic Background</p>
       <p>Flower Background</p>
     </div>

   </div>
   <div class='footer2'><p>© 2024 Everimaging, All Rights Reserved.</p></div>
</div>
""", unsafe_allow_html=True)
